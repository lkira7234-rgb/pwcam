"""Детекция и трекинг лиц для PWcam.

Детектор: YuNet (ONNX, если файл модели есть) или Haar-каскады OpenCV (запасной вариант).
Трекер: сопоставляет детекции между кадрами по IoU/близости центров, сглаживает рамки,
            чтобы чёрные квадраты плавно следовали за движениями головы и не мерцали.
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

Box = Tuple[float, float, float, float]  # x, y, w, h в пикселях исходного кадра


def _iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def _nms(boxes: Sequence[Box], thresh: float = 0.35) -> List[Box]:
    """Убирает дубли детекций, оставляя рамки побольше."""
    result: List[Box] = []
    for box in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        if all(_iou(box, kept) < thresh for kept in result):
            result.append(box)
    return result


class _HaarBackend:
    """Классические каскады Хаара из комплекта OpenCV (работают офлайн без модели)."""

    name = "haar"

    def __init__(self) -> None:
        classifier = getattr(cv2, "CascadeClassifier", None)
        if classifier is None:
            # В OpenCV 5.x классические каскады убраны — остаётся только YuNet.
            raise RuntimeError("В установленной версии OpenCV нет Haar-каскадов")
        base = Path(cv2.data.haarcascades)
        self.frontal = classifier(str(base / "haarcascade_frontalface_default.xml"))
        self.profile = classifier(str(base / "haarcascade_profileface.xml"))
        if self.frontal.empty():
            raise RuntimeError("Не удалось загрузить Haar-каскад OpenCV")

    def detect(self, frame: np.ndarray) -> List[Box]:
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        # Детектим на уменьшенной копии — быстрее и стабильнее для крупных лиц.
        scale = 640.0 / max(w, h) if max(w, h) > 640 else 1.0
        if scale != 1.0:
            g = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            g = gray
        gh, gw = g.shape[:2]
        min_side = max(24, int(min(gw, gh) * 0.07))

        boxes: List[Box] = []
        frontal = self.frontal.detectMultiScale(
            g, scaleFactor=1.08, minNeighbors=5, minSize=(min_side, min_side)
        )
        for x, y, bw, bh in frontal:
            boxes.append((float(x), float(y), float(bw), float(bh)))

        if not self.profile.empty():
            # Профильный каскад обучен на одном направлении — прогоняем кадр и его отражение.
            for flip in (False, True):
                src = cv2.flip(g, 1) if flip else g
                found = self.profile.detectMultiScale(
                    src, scaleFactor=1.08, minNeighbors=7, minSize=(min_side, min_side)
                )
                for x, y, bw, bh in found:
                    if flip:
                        x = gw - x - bw
                    boxes.append((float(x), float(y), float(bw), float(bh)))

        return [(x / scale, y / scale, bw / scale, bh / scale) for x, y, bw, bh in boxes]


class _YuNetBackend:
    """YuNet (OpenCV FaceDetectorYN) — точнее и лучше держит повороты головы."""

    name = "yunet"

    def __init__(self, model_path: Path) -> None:
        self._det = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold=0.6, nms_threshold=0.3, top_k=5000
        )

    def detect(self, frame: np.ndarray) -> List[Box]:
        h, w = frame.shape[:2]
        scale = 640.0 / max(w, h) if max(w, h) > 640 else 1.0
        if scale != 1.0:
            img = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            img = frame
        ih, iw = img.shape[:2]
        self._det.setInputSize((iw, ih))
        _, faces = self._det.detect(img)
        if faces is None:
            return []
        result: List[Box] = []
        for face in faces:
            score = float(face[-1])
            if score < 0.6:
                continue
            x, y, bw, bh = (float(v) / scale for v in face[:4])
            result.append((x, y, bw, bh))
        return result


def create_backend(model_path: Optional[Path] = None):
    """Возвращает лучший доступный детектор: YuNet, если есть модель, иначе Haar (OpenCV 4.x)."""
    if model_path is not None and Path(model_path).is_file():
        try:
            return _YuNetBackend(Path(model_path))
        except Exception:  # noqa: BLE001 — модель может быть повреждена/несовместима
            log.exception("Не удалось загрузить YuNet (%s), переключаюсь на Haar", model_path)
    try:
        return _HaarBackend()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Не удалось создать детектор лиц: нужна модель YuNet "
            "(models/face_detection_yunet_2023mar.onnx). Запусти: python tools/download_models.py"
        ) from exc


@dataclass
class _Track:
    box: Box
    missed: int = 0


def _match_score(track_box: Box, det_box: Box) -> float:
    overlap = _iou(track_box, det_box)
    if overlap >= 0.12:
        return overlap
    # Резкое движение: рамка не пересеклась, но центры ещё рядом — считаем той же головой.
    ax, ay = track_box[0] + track_box[2] / 2, track_box[1] + track_box[3] / 2
    bx, by = det_box[0] + det_box[2] / 2, det_box[1] + det_box[3] / 2
    area = max(track_box[2] * track_box[3], det_box[2] * det_box[3])
    if math.hypot(ax - bx, ay - by) < 0.4 * math.sqrt(area):
        return 0.05
    return 0.0


class FaceTracker:
    """Детектит лица (не каждый кадр) и ведёт сглаженные треки между детекциями."""

    def __init__(
        self,
        backend,
        *,
        detect_every: int = 2,
        smooth: float = 0.5,
        max_missed_ticks: int = 8,
        margin: float = 0.12,
    ) -> None:
        self.backend = backend
        self.detect_every = max(1, detect_every)
        self.smooth = min(max(smooth, 0.05), 1.0)
        self.max_missed_ticks = max_missed_ticks
        self.margin = margin
        self._tracks: List[_Track] = []
        self._frame = 0

    def reset(self) -> None:
        self._tracks.clear()
        self._frame = 0

    def update(self, frame: np.ndarray, frame_index: Optional[int] = None) -> List[Box]:
        """Возвращает рамки для закраски (уже расширенные на margin), в координатах кадра."""
        idx = self._frame if frame_index is None else frame_index
        if idx % self.detect_every == 0:
            self._associate(self.backend.detect(frame))
        self._frame = idx + 1
        return [self._expand(track.box, frame.shape[1], frame.shape[0]) for track in self._tracks]

    def _associate(self, detections: Sequence[Box]) -> None:
        dets = _nms(detections)
        tracks = self._tracks

        pairs = []
        for ti, track in enumerate(tracks):
            for di, det in enumerate(dets):
                score = _match_score(track.box, det)
                if score > 0.0:
                    pairs.append((score, ti, di))
        pairs.sort(key=lambda p: p[0], reverse=True)

        used_tracks, used_dets = set(), set()
        alpha = self.smooth
        for _score, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            track, det = tracks[ti], dets[di]
            track.box = tuple((1.0 - alpha) * old + alpha * new for old, new in zip(track.box, det))
            track.missed = 0
            used_tracks.add(ti)
            used_dets.add(di)

        for di, det in enumerate(dets):
            if di not in used_dets:
                tracks.append(_Track(box=det))

        for ti, track in enumerate(tracks):
            if ti not in used_tracks:
                track.missed += 1
        tracks[:] = [t for t in tracks if t.missed <= self.max_missed_ticks]

    def _expand(self, box: Box, width: int, height: int) -> Box:
        x, y, w, h = box
        mx, my = w * self.margin, h * self.margin
        x1 = max(0.0, x - mx)
        y1 = max(0.0, y - my)
        x2 = min(float(width), x + w + mx)
        y2 = min(float(height), y + h + my)
        return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)
