"""Превращение видео в кружок (video note) с закрытыми лицами.

Пайплайн:
1. ffprobe читает параметры исходника (длительность, поворот, звук).
2. OpenCV читает кадры, детектор находит лица, трекер ведёт их между кадрами.
3. Лица закрашиваются чёрными квадратами, кадр обрезается в квадрат 1:1 и
   масштабируется до 384×384.
4. ffmpeg собирает финальный MP4: H.264 baseline, yuv420p, faststart — формат,
   который Telegram принимает как настоящий кружок (sendVideoNote), со звуком.
5. Временные файлы удаляются вызывающей стороной (см. bot.py), плюс есть
   страховочная очистка старых папок при старте.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2

from .face_tracker import FaceTracker, create_backend

log = logging.getLogger(__name__)

OUTPUT_SIZE = 384  # диаметр кружка в пикселях (Telegram рекомендует 240–640)
MAX_DURATION = 59.0  # у video note лимит 60 секунд, берём с запасом
MAX_OUTPUT_BYTES = 12 * 1024 * 1024  # держим файл небольшим, чтобы кружок точно отправился
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"


class ProcessingError(Exception):
    """Ошибка, текст которой можно показать пользователю."""


# --------------------------------------------------------------------------- #
# Поиск ffmpeg / ffprobe
# --------------------------------------------------------------------------- #

def _find_binary(name: str) -> str:
    env = os.environ.get(f"{name.upper()}_PATH")
    if env and Path(env).is_file():
        return env

    found = shutil.which(name)
    if found:
        return found

    candidates = []
    # переносимая сборка внутри проекта (tools/ffmpeg/... или tools/<любая папка ffmpeg*>/bin/)
    tools_dir = BASE_DIR / "tools"
    if tools_dir.is_dir():
        for pattern in (f"ffmpeg*/**/bin/{name}.exe", f"ffmpeg*/**/bin/{name}"):
            candidates += sorted(p for p in tools_dir.glob(pattern) if p.is_file())
        candidates += [tools_dir / "bin" / f"{name}.exe", tools_dir / "bin" / name]

    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates += [
            Path(local) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe",
            Path(local) / "Microsoft" / "WindowsApps" / f"{name}.exe",
        ]
        winget_dir = Path(local) / "Microsoft" / "WinGet" / "Packages"
        if winget_dir.is_dir():
            candidates += sorted(winget_dir.glob(f"Gyan.FFmpeg*/**/bin/{name}.exe"))

    candidates += [
        Path("C:/ffmpeg/bin") / f"{name}.exe",
        Path("C:/Program Files/ffmpeg/bin") / f"{name}.exe",
        Path("/usr/bin") / name,
        Path("/usr/local/bin") / name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    raise ProcessingError(
        "Обработка видео временно недоступна: на сервере не найден ffmpeg. "
        "Установи ffmpeg и перезапусти бота."
    )


# --------------------------------------------------------------------------- #
# Метаданные видео
# --------------------------------------------------------------------------- #

@dataclass
class VideoInfo:
    duration: float
    width: int
    height: int
    rotation: int
    has_audio: bool
    fps: float


def _to_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _parse_fps(value: Optional[str]) -> float:
    if not value:
        return 0.0
    if "/" in value:
        num, _, den = value.partition("/")
        den_f = _to_float(den)
        return _to_float(num) / den_f if den_f else 0.0
    return _to_float(value)


def probe_video(path: str | Path) -> VideoInfo:
    ffprobe = _find_binary("ffprobe")
    cmd = [
        ffprobe, "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProcessingError("Не удалось прочитать видео.") from exc
    if proc.returncode != 0:
        log.warning("ffprobe вернул ошибку: %s", (proc.stderr or "")[-1000:])
        raise ProcessingError("Не удалось прочитать видео.")

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    video = next(
        (
            s for s in streams
            if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    if video is None:
        raise ProcessingError("В файле нет видеодорожки.")

    duration = _to_float((data.get("format") or {}).get("duration")) or _to_float(video.get("duration"))
    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ProcessingError("Не удалось определить размеры видео.")

    rotation = 0
    for side_data in video.get("side_data_list") or []:
        if "rotation" in side_data:
            rotation = int(round(_to_float(side_data["rotation"])))
            break
    else:
        tags = video.get("tags") or {}
        if "rotate" in tags:
            rotation = int(round(_to_float(tags["rotate"])))
    rotation %= 360
    if rotation not in (0, 90, 180, 270):
        rotation = min((0, 90, 180, 270), key=lambda a: min(abs(a - rotation), 360 - abs(a - rotation)))

    return VideoInfo(
        duration=duration,
        width=width,
        height=height,
        rotation=rotation,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        fps=_parse_fps(video.get("avg_frame_rate") or video.get("r_frame_rate")),
    )


def _rotate_frame(frame, rotation: int):
    """Поворачивает кадр по метаданным ffprobe (OpenCV авто-поворот отключён).

    Направление сверено с ffmpeg autorotate: rotation=90 из ffprobe — это поворот
    кадра на 90° против часовой стрелки, rotation=270 — по часовой.
    """
    if rotation == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if rotation == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return frame


# --------------------------------------------------------------------------- #
# Обработка
# --------------------------------------------------------------------------- #

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def ensure_model(model_path: Optional[Path] = None, *, timeout: float = 30.0, force: bool = False) -> Optional[Path]:
    """Возвращает путь к модели YuNet, при необходимости скачивая её.

    Если скачать не удалось, возвращает None (тогда используется Haar на OpenCV 4.x).
    """
    import urllib.request

    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

    def _valid(p: Path) -> bool:
        try:
            return p.is_file() and p.stat().st_size > 50_000
        except OSError:
            return False

    if not force and _valid(path):
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(YUNET_URL, timeout=timeout) as response:
            data = response.read()
        if data.startswith(b"version https://git-lfs") or len(data) < 50_000:
            raise ValueError("получен не файл модели")
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)
        log.info("Модель YuNet скачана: %s (%d КБ)", path, len(data) // 1024)
        return path
    except Exception as exc:  # noqa: BLE001
        log.warning("Не удалось скачать модель YuNet (%s): %s", path, exc)
        return path if _valid(path) else None


def _build_tracker(model_path: Optional[Path]) -> FaceTracker:
    model = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not model.is_file():
        model = ensure_model(model) or model
    try:
        backend = create_backend(model if model.is_file() else None)
    except RuntimeError as exc:
        raise ProcessingError(
            "Детектор лиц недоступен на сервере. Установи модель YuNet и перезапусти бота."
        ) from exc
    detect_every = 1 if backend.name == "yunet" else 2
    return FaceTracker(backend, detect_every=detect_every)


def process_video(
    src: str | Path,
    dst: str | Path,
    workdir: str | Path,
    *,
    model_path: Optional[Path] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> float:
    """Обрабатывает видео и пишет готовый кружок в ``dst``. Возвращает длительность, сек."""
    src, dst, workdir = str(src), str(dst), Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    info = probe_video(src)
    tracker = _build_tracker(model_path)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ProcessingError("Не удалось открыть видео.")

    proc_path = workdir / "processed.mp4"
    writer = None
    frames = 0
    try:
        # OpenCV умеет сам применять поворот из метаданных — отключаем, чтобы не повернуть дважды.
        try:
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        except Exception:  # noqa: BLE001
            pass

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0 or fps > 240:
            fps = info.fps or 30.0
        fps = min(max(fps, 1.0), 120.0)
        max_frames = max(1, int(MAX_DURATION * fps))

        writer = cv2.VideoWriter(
            str(proc_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (OUTPUT_SIZE, OUTPUT_SIZE)
        )
        if not writer.isOpened():
            raise ProcessingError("Не удалось подготовить кодировщик видео.")

        total_frames = max_frames
        if 0 < info.duration <= MAX_DURATION:
            total_frames = max(1, min(max_frames, int(round(info.duration * fps))))

        last_report = 0.0
        while frames < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            frame = _rotate_frame(frame, info.rotation)
            height, width = frame.shape[:2]

            for x, y, bw, bh in tracker.update(frame, frames):
                x1, y1 = max(0, int(math.floor(x))), max(0, int(math.floor(y)))
                x2, y2 = min(width, int(math.ceil(x + bw))), min(height, int(math.ceil(y + bh)))
                if x2 > x1 and y2 > y1:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), thickness=cv2.FILLED)

            # Квадратный кроп по центру — из него Telegram делает круг.
            side = min(width, height)
            x0 = (width - side) // 2
            y0 = (height - side) // 2
            crop = frame[y0:y0 + side, x0:x0 + side]
            if side != OUTPUT_SIZE:
                interp = cv2.INTER_AREA if side > OUTPUT_SIZE else cv2.INTER_LINEAR
                crop = cv2.resize(crop, (OUTPUT_SIZE, OUTPUT_SIZE), interpolation=interp)
            writer.write(crop)
            frames += 1

            if progress is not None and frames % 15 == 0:
                now = time.monotonic()
                if now - last_report >= 1.0:
                    last_report = now
                    try:
                        progress(min(0.95, frames / total_frames))
                    except Exception:  # noqa: BLE001 — прогресс не должен ломать обработку
                        log.debug("progress callback failed", exc_info=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if frames == 0:
        raise ProcessingError("Не удалось прочитать ни одного кадра.")

    duration = min(frames / fps, MAX_DURATION)
    try:
        _encode_video_note(proc_path, dst, src, info, fps, duration)
    finally:
        try:
            proc_path.unlink(missing_ok=True)
        except OSError:
            pass

    if progress is not None:
        try:
            progress(1.0)
        except Exception:  # noqa: BLE001
            pass
    return duration


def _encode_video_note(
    processed: Path,
    dst: str,
    original: str,
    info: VideoInfo,
    fps: float,
    duration: float,
) -> None:
    ffmpeg = _find_binary("ffmpeg")
    out_fps = min(fps, 30.0)

    for crf in (26, 30, 34, 38):
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(processed)]
        if info.has_audio:
            cmd += ["-i", original]
        cmd += ["-map", "0:v:0"]
        if info.has_audio:
            cmd += ["-map", "1:a:0?"]
        cmd += [
            "-vf", f"scale={OUTPUT_SIZE}:{OUTPUT_SIZE}:flags=lanczos,setsar=1",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", str(crf),
            "-profile:v", "baseline",
            "-level", "3.0",
            "-pix_fmt", "yuv420p",
            "-r", f"{out_fps:.3f}",
        ]
        if info.has_audio:
            cmd += ["-c:a", "aac", "-b:a", "64k", "-ac", "1", "-ar", "44100"]
        cmd += [
            "-t", f"{duration:.3f}",
            "-movflags", "+faststart",
            "-f", "mp4",
            dst,
        ]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ProcessingError("Не удалось закодировать видео.") from exc
        if proc.returncode != 0:
            log.error("ffmpeg завершился с ошибкой: %s", (proc.stderr or "")[-3000:])
            raise ProcessingError("Не удалось закодировать видео.")

        size = Path(dst).stat().st_size
        log.info("Кружок закодирован: crf=%s, %.1f МБ, %.1f сек", crf, size / 1024 / 1024, duration)
        if size <= MAX_OUTPUT_BYTES:
            return

    log.warning("Файл всё ещё больше %d МБ после сжатия", MAX_OUTPUT_BYTES // 1024 // 1024)


# --------------------------------------------------------------------------- #
# Временные файлы
# --------------------------------------------------------------------------- #

def make_workdir(temp_root: Optional[Path] = None) -> Path:
    return Path(tempfile.mkdtemp(prefix="pwcam_", dir=str(temp_root) if temp_root else None))


def cleanup_stale_dirs(temp_root: Optional[Path] = None, max_age_seconds: float = 3600.0) -> int:
    """Удаляет временные папки pwcam_*, оставшиеся после сбоя/перезапуска."""
    root = Path(temp_root) if temp_root else Path(tempfile.gettempdir())
    removed = 0
    now = time.time()
    try:
        candidates = list(root.glob("pwcam_*"))
    except OSError:
        return 0
    for path in candidates:
        try:
            if path.is_dir() and now - path.stat().st_mtime > max_age_seconds:
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed
