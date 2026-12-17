"""Автоматический блюр крови и «мясных» участков.

Семантической модели «гор» в проекте нет: детектор работает по цвету — ищет
насыщенные красно-бордовые области (кровь, открытые ткани), объединяет близкие
пятна, расширяет границы с запасом и сильно размывает/пикселизует их. Если
таких участков становится много (крупная сцена), размывается весь кадр.

Это эвристика, а не медицинский детектор: красная одежда, губы, огонь и т.п.
могут попасть под блюр. Поэтому режим по умолчанию выключен и включается
командой /gore on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

Box = Tuple[float, float, float, float]  # x, y, w, h в пикселях исходного кадра

# HSV-диапазоны крови: яркий красный и тёмный бордовый (две стороны шкалы H).
_BLOOD_RANGES = (
    ((0, 120, 25), (12, 255, 255)),
    ((168, 120, 25), (180, 255, 255)),
)


@dataclass
class _Track:
    box: Box
    last_frame: int
    missed: int = 0


def _iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def _union(a: Box, b: Box) -> Box:
    x1 = min(a[0], b[0])
    y1 = min(a[1], b[1])
    x2 = max(a[0] + a[2], b[0] + b[2])
    y2 = max(a[1] + a[3], b[1] + b[3])
    return (x1, y1, x2 - x1, y2 - y1)


def _merge_boxes(boxes: Sequence[Box], gap: float) -> List[Box]:
    """Склеивает пересекающиеся/близкие рамки, чтобы не блюрить по кусочкам."""
    result: List[Box] = []
    for box in boxes:
        x, y, w, h = box
        expanded = (x - gap, y - gap, w + gap * 2, h + gap * 2)
        merged = False
        for i, kept in enumerate(result):
            if _iou(expanded, kept) > 0.0 or _iou(expanded, (kept[0] - gap, kept[1] - gap, kept[2] + gap * 2, kept[3] + gap * 2)) > 0.0:
                result[i] = _union(kept, box)
                merged = True
                break
        if not merged:
            result.append(box)
    # После объединения рамки могли снова пересечься — повторяем, пока есть изменения.
    changed = True
    while changed:
        changed = False
        for i in range(len(result)):
            for j in range(i + 1, len(result)):
                if _iou(result[i], result[j]) > 0.0:
                    result[i] = _union(result[i], result[j])
                    result.pop(j)
                    changed = True
                    break
            if changed:
                break
    return result


class GoreBlur:
    """Ищет красно-бордовые участки и ведёт их между кадрами."""

    def __init__(
        self,
        *,
        detect_size: int = 480,
        min_area_ratio: float = 0.0025,
        full_frame_ratio: float = 0.12,
        expand: float = 0.25,
        hold_frames: int = 3,
        smooth: float = 0.6,
    ) -> None:
        self.detect_size = max(160, int(detect_size))
        self.min_area_ratio = max(0.0001, float(min_area_ratio))
        self.full_frame_ratio = min(max(float(full_frame_ratio), 0.02), 0.8)
        self.expand = max(0.0, float(expand))
        self.hold_frames = max(0, int(hold_frames))
        self.smooth = min(max(float(smooth), 0.05), 1.0)
        self._tracks: List[_Track] = []
        self._full_until = -1
        self.frames_with_gore = 0
        self.full_frames = 0
        self.max_regions = 0

    def _detect(self, frame: np.ndarray) -> Tuple[List[Box], float]:
        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            return [], 0.0
        scale = min(1.0, self.detect_size / float(max(height, width)))
        small = (
            frame
            if scale >= 1.0
            else cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
        )
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in _BLOOD_RANGES:
            mask |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))

        # Дополнительно требуем «красность» в BGR: кожа и бордовые тени имеют
        # меньший перевес красного канала, чем кровь.
        b, g, r = cv2.split(small.astype(np.int16))
        red_dominant = (
            (r > 60)
            & (r - g > 45)
            & (r - b > 45)
            & (r > 1.35 * np.maximum(g, 1))
        )
        mask = cv2.bitwise_and(mask, red_dominant.astype(np.uint8) * 255)

        # Убираем одиночные пиксели и склеиваем пятна рядом.
        mask = cv2.medianBlur(mask, 3)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)

        total = float(small.shape[0] * small.shape[1])
        coverage = float(np.count_nonzero(mask)) / max(total, 1.0)
        num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
        min_area = max(24.0, total * self.min_area_ratio)
        boxes: List[Box] = []
        for i in range(1, num):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < min_area or w < 4 or h < 4:
                continue
            if max(w, h) / max(1, min(w, h)) > 14.0:
                continue
            pad = self.expand * max(w, h) + 4.0
            x1 = max(0.0, x - pad)
            y1 = max(0.0, y - pad)
            x2 = min(float(small.shape[1]), x + w + pad)
            y2 = min(float(small.shape[0]), y + h + pad)
            boxes.append((x1 / scale, y1 / scale, (x2 - x1) / scale, (y2 - y1) / scale))
        return _merge_boxes(boxes, gap=6.0 / scale), coverage

    def update(self, frame: np.ndarray, frame_index: int) -> Tuple[List[Box], bool]:
        """Возвращает (рамки для блюра, размывать ли весь кадр)."""
        detections, coverage = self._detect(frame)
        full = coverage >= self.full_frame_ratio
        if full:
            self._full_until = max(self._full_until, frame_index + self.hold_frames)

        # Сопоставляем пятна с треками, чтобы блюр не дёргался между кадрами.
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        pairs = []
        for ti, track in enumerate(self._tracks):
            for di, det in enumerate(detections):
                iou = _iou(track.box, det)
                if iou > 0.02:
                    pairs.append((iou, ti, di))
        pairs.sort(key=lambda p: p[0], reverse=True)
        alpha = self.smooth
        for _iou_value, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            track, det = self._tracks[ti], detections[di]
            track.box = tuple((1.0 - alpha) * old + alpha * new for old, new in zip(track.box, det))  # type: ignore[assignment]
            track.last_frame = frame_index
            track.missed = 0
            used_tracks.add(ti)
            used_dets.add(di)
        for di, det in enumerate(detections):
            if di not in used_dets:
                self._tracks.append(_Track(box=det, last_frame=frame_index))
        for ti, track in enumerate(self._tracks):
            if ti not in used_tracks:
                track.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.hold_frames]

        height, width = frame.shape[:2]
        if frame_index <= self._full_until:
            self.frames_with_gore += 1
            self.full_frames += 1
            self.max_regions = max(self.max_regions, max(1, len(self._tracks)))
            return [(0.0, 0.0, float(width), float(height))], True

        boxes = [track.box for track in self._tracks]
        if boxes:
            self.frames_with_gore += 1
            self.max_regions = max(self.max_regions, len(boxes))
        return boxes, False


def blur_regions(frame: np.ndarray, boxes: Sequence[Box], *, full_frame: bool = False) -> None:
    """Сильно размывает и пикселизует участки (in-place)."""
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        return
    for box in boxes:
        x, y, w, h = box
        x1 = max(0, int(math.floor(x)))
        y1 = max(0, int(math.floor(y)))
        x2 = min(width, int(math.ceil(x + w)))
        y2 = min(height, int(math.ceil(y + h)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = frame[y1:y2, x1:x2]
        block = max(6, int(round(min(roi.shape[:2]) / (10.0 if full_frame else 16.0))))
        small_w = max(1, roi.shape[1] // block)
        small_h = max(1, roi.shape[0] // block)
        tiny = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
        k = max(3, (min(tiny.shape[:2]) // 2) * 2 + 1)
        tiny = cv2.GaussianBlur(tiny, (k, k), 0)
        blurred = cv2.resize(tiny, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
        frame[y1:y2, x1:x2] = blurred
