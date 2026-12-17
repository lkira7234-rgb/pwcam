"""Рендер скелета (костей) поверх видео.

Модель: YOLOv8n-pose в ONNX (17 ключевых точек COCO на человека), запускается
через OpenCV DNN — без новых зависимостей. Детекция выполняется не каждый кадр,
а с заданной частотой; между детекциями треки сглаживаются и экстраполируются,
чтобы кости двигались плавно и не «дёргались».

Стиль отрисовки — как арматура в 3D-редакторе: тёмная обводка, цветные «кости»
(левая сторона — голубая, правая — оранжевая, корпус — светлый), круглые суставы.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Индексы COCO-17:
# 0 нос, 1/2 глаза, 3/4 уши, 5/6 плечи, 7/8 локти, 9/10 запястья,
# 11/12 бёдра, 13/14 колени, 15/16 стопы.
KPT_COUNT = 17

# (точка A, точка B, сторона: "center" | "left" | "right")
EDGES: Tuple[Tuple[int, int, str], ...] = (
    (5, 6, "center"),    # плечи
    (11, 12, "center"),  # таз
    (5, 7, "left"),      # левое плечо → локоть
    (7, 9, "left"),      # левый локоть → запястье
    (6, 8, "right"),     # правое плечо → локоть
    (8, 10, "right"),    # правый локоть → запястье
    (5, 11, "left"),     # левая сторона корпуса
    (6, 12, "right"),    # правая сторона корпуса
    (11, 13, "left"),    # левое бедро → колено
    (13, 15, "left"),    # левое колено → стопа
    (12, 14, "right"),   # правое бедро → колено
    (14, 16, "right"),   # правое колено → стопа
    (0, 1, "center"),    # нос → левый глаз
    (0, 2, "center"),    # нос → правый глаз
    (1, 3, "left"),      # левый глаз → ухо
    (2, 4, "right"),     # правый глаз → ухо
)

# BGR-цвета
COLOR_OUTLINE = (10, 10, 12)
COLOR_CENTER = (235, 245, 245)   # светлый корпус
COLOR_LEFT = (255, 210, 70)      # голубой (левая сторона)
COLOR_RIGHT = (70, 180, 255)     # оранжевый (правая сторона)
COLOR_JOINT = (250, 250, 250)
COLOR_JOINT_CORE = (60, 200, 255)

KEYPOINT_CONF = 0.35


def _nms(boxes: np.ndarray, scores: np.ndarray, thresh: float = 0.5) -> List[int]:
    """NMS для рамок формата x1, y1, x2, y2. Возвращает индексы."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = list(np.argsort(-scores))
    keep: List[int] = []
    while order:
        i = order.pop(0)
        keep.append(i)
        if not order:
            break
        rest = np.asarray(order)
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = [j for j, v in zip(order, iou) if v < thresh]
    return keep


@dataclass
class PoseDetection:
    """Оценка позы одного человека в координатах исходного кадра."""

    bbox: Tuple[float, float, float, float]  # x, y, w, h
    score: float
    keypoints: np.ndarray  # (17, 3): x, y, confidence


class PoseEstimator:
    """YOLOv8-pose ONNX через OpenCV DNN."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: int = 320,
        score_threshold: float = 0.35,
        nms_threshold: float = 0.5,
        max_persons: int = 6,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise RuntimeError(f"Не найдена модель позы: {path}")
        self._net = cv2.dnn.readNetFromONNX(str(path))
        self._input_size = int(input_size)
        self._score_threshold = float(score_threshold)
        self._nms_threshold = float(nms_threshold)
        self._max_persons = max(1, int(max_persons))
        self._output_names = self._net.getUnconnectedOutLayersNames()

    def detect(self, frame: np.ndarray) -> List[PoseDetection]:
        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            return []
        size = self._input_size
        scale = min(size / width, size / height)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

        # Letterbox как при обучении YOLO: серые поля, изображение по центру.
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, swapRB=True, crop=False)
        self._net.setInput(blob)
        outputs = self._net.forward(self._output_names)
        if not outputs:
            return []
        pred = np.asarray(outputs[0])
        if pred.ndim == 3:
            pred = pred[0]
        # YOLOv8-pose: (56, N) -> (N, 56): 4 bbox + 1 person score + 17*3 keypoints.
        if pred.ndim != 2:
            return []
        if pred.shape[0] == 5 + KPT_COUNT * 3 and pred.shape[1] != 5 + KPT_COUNT * 3:
            pred = pred.T
        if pred.shape[1] < 5 + KPT_COUNT * 3:
            return []

        scores = pred[:, 4]
        mask = scores >= self._score_threshold
        if not np.any(mask):
            return []
        pred = pred[mask]
        scores = scores[mask]

        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x1 = (cx - bw / 2.0 - pad_x) / scale
        y1 = (cy - bh / 2.0 - pad_y) / scale
        x2 = (cx + bw / 2.0 - pad_x) / scale
        y2 = (cy + bh / 2.0 - pad_y) / scale
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        keep = _nms(boxes, scores, self._nms_threshold)[: self._max_persons]

        results: List[PoseDetection] = []
        for i in keep:
            kp = pred[i, 5: 5 + KPT_COUNT * 3].reshape(KPT_COUNT, 3).astype(np.float32, copy=True)
            kp[:, 0] = (kp[:, 0] - pad_x) / scale
            kp[:, 1] = (kp[:, 1] - pad_y) / scale
            kp[:, 2] = np.clip(kp[:, 2], 0.0, 1.0)
            bx1, by1, bx2, by2 = boxes[i]
            results.append(
                PoseDetection(
                    bbox=(float(bx1), float(by1), float(max(0.0, bx2 - bx1)), float(max(0.0, by2 - by1))),
                    score=float(scores[i]),
                    keypoints=kp,
                )
            )
        return results


@dataclass
class _Track:
    kp: np.ndarray          # (17, 3) сглаженные точки на момент последней детекции
    bbox: Tuple[float, float, float, float]
    score: float
    velocity: np.ndarray    # (17, 2) смещение за кадр
    last_frame: int
    missed: int = 0


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def _match_score(track: _Track, det_bbox: Tuple[float, float, float, float]) -> float:
    overlap = _iou(track.bbox, det_bbox)
    if overlap >= 0.1:
        return overlap
    ax, ay = track.bbox[0] + track.bbox[2] / 2, track.bbox[1] + track.bbox[3] / 2
    bx, by = det_bbox[0] + det_bbox[2] / 2, det_bbox[1] + det_bbox[3] / 2
    area = max(track.bbox[2] * track.bbox[3], det_bbox[2] * det_bbox[3], 1.0)
    if math.hypot(ax - bx, ay - by) < 0.45 * math.sqrt(area):
        return 0.05
    return 0.0


class PoseTracker:
    """Запускает тяжёлую модель позы не каждый кадр и сглаживает скелеты."""

    def __init__(
        self,
        estimator: PoseEstimator,
        *,
        detect_every: int = 3,
        smooth: float = 0.65,
        max_missed: int = 2,
    ) -> None:
        self.estimator = estimator
        self.detect_every = max(1, int(detect_every))
        self.smooth = min(max(float(smooth), 0.05), 1.0)
        self.max_missed = max(0, int(max_missed))
        self._tracks: List[_Track] = []
        self.max_persons = 0
        self.detections_done = 0

    def _associate(self, dets: Sequence[PoseDetection], frame_idx: int, frame_diag: float) -> None:
        tracks = self._tracks
        pairs = []
        for ti, track in enumerate(tracks):
            for di, det in enumerate(dets):
                score = _match_score(track, det.bbox)
                if score > 0.0:
                    pairs.append((score, ti, di))
        pairs.sort(key=lambda p: p[0], reverse=True)

        used_tracks, used_dets = set(), set()
        alpha = self.smooth
        max_speed = max(3.0, frame_diag * 0.04)  # максимум пикселей в кадр на точку

        for _score, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            track, det = tracks[ti], dets[di]
            dt = max(1, frame_idx - track.last_frame)
            predicted = track.kp[:, :2] + track.velocity * dt
            new_kp = det.keypoints
            smoothed = track.kp.copy()
            smoothed[:, :2] = (1.0 - alpha) * predicted + alpha * new_kp[:, :2]
            smoothed[:, 2] = alpha * new_kp[:, 2] + (1.0 - alpha) * track.kp[:, 2]

            step = (smoothed[:, :2] - track.kp[:, :2]) / dt
            # Точки с низкой уверенностью не должны разгонять трек.
            valid = (new_kp[:, 2] >= 0.25)[:, None]
            step = np.where(valid, step, 0.0)
            np.clip(step, -max_speed, max_speed, out=step)
            track.velocity = 0.5 * track.velocity + 0.5 * step

            track.kp = smoothed
            track.bbox = tuple(
                (1.0 - alpha) * old + alpha * new for old, new in zip(track.bbox, det.bbox)
            )
            track.score = det.score
            track.last_frame = frame_idx
            track.missed = 0
            used_tracks.add(ti)
            used_dets.add(di)

        for di, det in enumerate(dets):
            if di not in used_dets:
                tracks.append(
                    _Track(
                        kp=det.keypoints.copy(),
                        bbox=det.bbox,
                        score=det.score,
                        velocity=np.zeros((KPT_COUNT, 2), dtype=np.float32),
                        last_frame=frame_idx,
                    )
                )

        for ti, track in enumerate(tracks):
            if ti not in used_tracks:
                track.missed += 1
                track.velocity *= 0.5
        tracks[:] = [t for t in tracks if t.missed <= self.max_missed]

    def update(self, frame: np.ndarray, frame_index: int) -> List[np.ndarray]:
        """Возвращает список скелетов (17×3) для отрисовки на этом кадре."""
        frame_idx = int(frame_index)
        detect = frame_idx % self.detect_every == 0
        if detect:
            dets = self.estimator.detect(frame)
            self.detections_done += 1
            frame_diag = math.hypot(frame.shape[1], frame.shape[0])
            self._associate(dets, frame_idx, frame_diag)

        result: List[np.ndarray] = []
        for track in self._tracks:
            kp = track.kp.copy()
            if frame_idx != track.last_frame:
                dt = frame_idx - track.last_frame
                # Экстраполируем вперёд не дальше, чем на пару шагов детекции.
                dt = min(dt, self.detect_every * (1 + self.max_missed))
                if dt > 0:
                    kp[:, :2] += track.velocity * dt
                    kp[:, 2] *= 0.97 ** dt
            result.append(kp)
        if result:
            self.max_persons = max(self.max_persons, len(result))
        return result


def _side_color(side: str) -> Tuple[int, int, int]:
    if side == "left":
        return COLOR_LEFT
    if side == "right":
        return COLOR_RIGHT
    return COLOR_CENTER


def draw_skeleton(
    frame: np.ndarray,
    keypoints: np.ndarray,
    *,
    conf_threshold: float = KEYPOINT_CONF,
) -> None:
    """Рисует скелет поверх кадра (in-place)."""
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        return
    kp = np.asarray(keypoints, dtype=np.float32)
    if kp.shape != (KPT_COUNT, 3):
        return

    # Толщина зависит от размера исходника: после кропа до 384×384 линии
    # должны остаться хорошо заметными (примерно 2–3 px).
    t = max(2, int(round(min(height, width) * 2.2 / 384.0)))
    outline = t * 2 + 2
    joint_outer = int(round(t * 1.7)) + 2
    joint_inner = max(2, int(round(t * 1.25)))
    joint_core = max(1, t // 2)

    def pt(idx: int) -> Tuple[int, int]:
        return int(round(float(kp[idx, 0]))), int(round(float(kp[idx, 1])))

    def visible(idx: int) -> bool:
        return float(kp[idx, 2]) >= conf_threshold

    def bone(a: tuple[int, int], b: tuple[int, int], color: Tuple[int, int, int]) -> None:
        cv2.line(frame, a, b, COLOR_OUTLINE, outline, cv2.LINE_AA)
        cv2.line(frame, a, b, color, t, cv2.LINE_AA)

    for a, b, side in EDGES:
        if visible(a) and visible(b):
            bone(pt(a), pt(b), _side_color(side))

    # Шея и позвоночник — как центральные кости рига.
    shoulders = [i for i in (5, 6) if visible(i)]
    hips = [i for i in (11, 12) if visible(i)]
    if len(shoulders) == 2:
        sx = (kp[5, 0] + kp[6, 0]) / 2.0
        sy = (kp[5, 1] + kp[6, 1]) / 2.0
    else:
        sx = sy = None
    if len(hips) == 2:
        hx = (kp[11, 0] + kp[12, 0]) / 2.0
        hy = (kp[11, 1] + kp[12, 1]) / 2.0
    else:
        hx = hy = None
    if visible(0) and sx is not None and sy is not None:
        bone(pt(0), (int(round(sx)), int(round(sy))), COLOR_CENTER)
    if sx is not None and hx is not None:
        bone((int(round(sx)), int(round(sy))), (int(round(hx)), int(round(hy))), COLOR_CENTER)

    # Суставы: тёмный контур, светлая «головка», цветное ядро.
    for i in range(KPT_COUNT):
        if not visible(i):
            continue
        x, y = pt(i)
        cv2.circle(frame, (x, y), joint_outer + 2, COLOR_OUTLINE, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), joint_outer, COLOR_JOINT, -1, cv2.LINE_AA)
        color = COLOR_LEFT if i in (1, 3, 5, 7, 9, 11, 13, 15) else (
            COLOR_RIGHT if i in (2, 4, 6, 8, 10, 12, 14, 16) else COLOR_JOINT_CORE
        )
        cv2.circle(frame, (x, y), joint_inner, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), joint_core, COLOR_OUTLINE, -1, cv2.LINE_AA)
