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
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2

from .face_tracker import FaceTracker, create_backend
from .gore_blur import GoreBlur, blur_regions
from .pose_tracker import PoseEstimator, PoseTracker, draw_skeleton

log = logging.getLogger(__name__)

OUTPUT_SIZE = 384  # диаметр кружка в пикселях (Telegram рекомендует 240–640)
MAX_DURATION = 59.0  # у video note лимит 60 секунд, берём с запасом
MAX_OUTPUT_BYTES = 12 * 1024 * 1024  # держим файл небольшим, чтобы кружок точно отправился
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
DEFAULT_POSE_MODEL_PATH = BASE_DIR / "models" / "yolov8n-pose-320.onnx"
POSE_MODEL_MIN_BYTES = 1_000_000
TARGET_PERSON_FPS = 4.0  # сколько раз в секунду запускать тяжёлую модель позы


class ProcessingError(Exception):
    """Ошибка, текст которой можно показать пользователю."""


class ProcessingCancelled(Exception):
    """Обработка отменена пользователем."""


@dataclass
class ProcessingResult:
    """Итог обработки — из него бот собирает отчёт пользователю."""

    duration: float
    frames: int
    fps: float
    faces_max: int = 0
    skeleton_requested: bool = False
    skeleton_ok: bool = False
    skeleton_error: Optional[str] = None
    persons_max: int = 0
    skeleton_frames: int = 0
    gore_requested: bool = False
    gore_ok: bool = False
    gore_frames: int = 0
    gore_regions_max: int = 0
    gore_full_frames: int = 0
    output_bytes: int = 0
    crf: int = 0
    elapsed: float = 0.0


# progress(stage, value, detail): stage = "analyze" | "encode", value 0..1
ProgressCallback = Callable[[str, float, str], None]


def _emit_progress(
    progress: Optional[ProgressCallback], stage: str, value: float, detail: str = ""
) -> None:
    if progress is None:
        return
    try:
        progress(stage, max(0.0, min(1.0, float(value))), detail)
    except Exception:  # noqa: BLE001 — прогресс не должен ломать обработку
        log.debug("progress callback failed", exc_info=True)


def _raise_if_cancelled(cancel: Optional[threading.Event]) -> None:
    if cancel is not None and cancel.is_set():
        raise ProcessingCancelled()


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
POSE_MODEL_URL = (
    "https://raw.githubusercontent.com/lkira7234-rgb/pwcam/main/"
    "models/yolov8n-pose-320.onnx"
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


def ensure_pose_model(
    model_path: Optional[Path] = None, *, timeout: float = 120.0, force: bool = False
) -> Optional[Path]:
    """Возвращает путь к модели позы YOLOv8n-pose (скачивает при необходимости)."""
    import urllib.request

    path = Path(model_path) if model_path else DEFAULT_POSE_MODEL_PATH

    def _valid(p: Path) -> bool:
        try:
            return p.is_file() and p.stat().st_size > POSE_MODEL_MIN_BYTES
        except OSError:
            return False

    if not force and _valid(path):
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(POSE_MODEL_URL, headers={"User-Agent": "PWcam"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = response.read()
        if len(data) <= POSE_MODEL_MIN_BYTES:
            raise ValueError("получен слишком маленький файл модели")
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)
        log.info("Модель позы скачана: %s (%d МБ)", path, len(data) // 1024 // 1024)
        return path
    except Exception as exc:  # noqa: BLE001
        log.warning("Не удалось скачать модель позы (%s): %s", path, exc)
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


def _build_pose_tracker(
    model_path: Optional[Path], fps: float, cancel: Optional[threading.Event]
) -> PoseTracker:
    path = Path(model_path) if model_path else DEFAULT_POSE_MODEL_PATH
    _raise_if_cancelled(cancel)
    try:
        need_download = not path.is_file() or path.stat().st_size <= POSE_MODEL_MIN_BYTES
    except OSError:
        need_download = True
    if need_download:
        path = ensure_pose_model(path) or path
    _raise_if_cancelled(cancel)
    input_size = 640 if "640" in path.stem else 320
    estimator = PoseEstimator(path, input_size=input_size)
    detect_every = max(1, int(round(fps / TARGET_PERSON_FPS)))
    return PoseTracker(estimator, detect_every=detect_every)


def process_video(
    src: str | Path,
    dst: str | Path,
    workdir: str | Path,
    *,
    model_path: Optional[Path] = None,
    pose_model_path: Optional[Path] = None,
    with_skeleton: bool = False,
    with_gore: bool = False,
    progress: Optional[ProgressCallback] = None,
    cancel: Optional[threading.Event] = None,
) -> ProcessingResult:
    """Обрабатывает видео и пишет готовый кружок в ``dst``.

    progress(stage, value, detail) вызывается по мере работы; ``cancel`` —
    threading.Event, установка которого прерывает обработку (ProcessingCancelled).
    """
    started = time.monotonic()
    src, dst, workdir = str(src), str(dst), Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    _raise_if_cancelled(cancel)

    info = probe_video(src)
    _emit_progress(progress, "analyze", 0.0, "Проверяю видео")
    _raise_if_cancelled(cancel)
    tracker = _build_tracker(model_path)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ProcessingError("Не удалось открыть видео.")

    proc_path = workdir / "processed.mp4"
    writer = None
    frames = 0
    faces_max = 0
    skeleton_frames = 0
    persons_max = 0
    gore_frames = 0
    gore_regions_max = 0
    gore_full_frames = 0
    pose_tracker: Optional[PoseTracker] = None
    gore_blurrer: Optional[GoreBlur] = GoreBlur() if with_gore else None
    skeleton_ok = False
    skeleton_error: Optional[str] = None
    analyze_span = 0.80
    failed = False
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

        if with_skeleton:
            try:
                pose_tracker = _build_pose_tracker(pose_model_path, fps, cancel)
                skeleton_ok = True
            except ProcessingCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("Рендер костей недоступен: %s", exc)
                skeleton_error = str(exc) or "модель позы недоступна"
                pose_tracker = None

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
            _raise_if_cancelled(cancel)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            frame = _rotate_frame(frame, info.rotation)
            height, width = frame.shape[:2]

            # Лица и позы ищем на чистом кадре, до отрисовки скелета и блюра.
            face_boxes = tracker.update(frame, frames)
            if face_boxes:
                faces_max = max(faces_max, len(face_boxes))

            skeletons = []
            if pose_tracker is not None:
                skeletons = pose_tracker.update(frame, frames)
                if skeletons:
                    skeleton_frames += 1
                    persons_max = max(persons_max, len(skeletons))

            # Кровь/гор: размываем найденные участки (или весь кадр при большой площади).
            if gore_blurrer is not None:
                gore_boxes, gore_full = gore_blurrer.update(frame, frames)
                if gore_boxes:
                    gore_frames += 1
                    if gore_full:
                        gore_full_frames += 1
                    blur_regions(frame, gore_boxes, full_frame=gore_full)

            # Скелет поверх блюра — кости остаются чёткими; лица закрываем последними.
            for kp in skeletons:
                draw_skeleton(frame, kp)

            for x, y, bw, bh in face_boxes:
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

            now = time.monotonic()
            if now - last_report >= 0.7 or frames == total_frames:
                last_report = now
                frac = analyze_span * min(1.0, frames / total_frames)
                _emit_progress(progress, "analyze", frac, f"Кадр {frames} из {total_frames}")
    except BaseException:
        failed = True
        raise
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if failed:
            # Удаляем после release(): на Windows открытый VideoWriter не даёт удалить файл.
            try:
                proc_path.unlink(missing_ok=True)
            except OSError:
                pass

    try:
        _raise_if_cancelled(cancel)
        if frames == 0:
            raise ProcessingError("Не удалось прочитать ни одного кадра.")
    except BaseException:
        try:
            proc_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    duration = min(frames / fps, MAX_DURATION)
    if pose_tracker is not None:
        persons_max = max(persons_max, pose_tracker.max_persons)
    if gore_blurrer is not None:
        gore_regions_max = max(gore_regions_max, gore_blurrer.max_regions)

    _emit_progress(progress, "encode", analyze_span + 0.02, "Собираю кружочек")
    try:
        crf, output_bytes = _encode_video_note(
            proc_path, dst, src, info, fps, duration, cancel=cancel
        )
    except BaseException:
        try:
            Path(dst).unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        try:
            proc_path.unlink(missing_ok=True)
        except OSError:
            pass

    _emit_progress(progress, "encode", 1.0, "Готово")
    result = ProcessingResult(
        duration=duration,
        frames=frames,
        fps=fps,
        faces_max=faces_max,
        skeleton_requested=bool(with_skeleton),
        skeleton_ok=skeleton_ok,
        skeleton_error=skeleton_error,
        persons_max=persons_max,
        skeleton_frames=skeleton_frames,
        gore_requested=bool(with_gore),
        gore_ok=bool(with_gore),
        gore_frames=gore_frames,
        gore_regions_max=gore_regions_max,
        gore_full_frames=gore_full_frames,
        output_bytes=output_bytes,
        crf=crf,
        elapsed=time.monotonic() - started,
    )
    log.info(
        "Готово: %.1f с, кадров %d, лиц до %d, кости=%s (людей до %d), кровь=%s (кадров %d), %.2f МБ, crf=%d",
        duration, frames, faces_max, "вкл" if skeleton_ok else "выкл",
        persons_max, "вкл" if with_gore else "выкл", gore_frames,
        output_bytes / 1024 / 1024, crf,
    )
    return result


def _encode_video_note(
    processed: Path,
    dst: str,
    original: str,
    info: VideoInfo,
    fps: float,
    duration: float,
    *,
    cancel: Optional[threading.Event] = None,
) -> tuple[int, int]:
    """Кодирует готовый MP4; возвращает (использованный CRF, размер в байтах)."""
    ffmpeg = _find_binary("ffmpeg")
    out_fps = min(fps, 30.0)
    last_crf = 0
    last_size = 0

    for crf in (26, 30, 34, 38):
        _raise_if_cancelled(cancel)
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
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
        except OSError as exc:
            raise ProcessingError("Не удалось закодировать видео.") from exc

        deadline = time.monotonic() + 600.0
        stderr = ""
        while True:
            if cancel is not None and cancel.is_set():
                proc.kill()
                try:
                    proc.communicate(timeout=5)
                except Exception:  # noqa: BLE001
                    pass
                raise ProcessingCancelled()
            if time.monotonic() > deadline:
                proc.kill()
                try:
                    proc.communicate(timeout=5)
                except Exception:  # noqa: BLE001
                    pass
                raise ProcessingError("Не удалось закодировать видео.")
            try:
                _stdout, stderr = proc.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue

        if proc.returncode != 0:
            log.error("ffmpeg завершился с ошибкой: %s", (stderr or "")[-3000:])
            raise ProcessingError("Не удалось закодировать видео.")

        last_crf = crf
        last_size = Path(dst).stat().st_size
        log.info("Кружок закодирован: crf=%s, %.1f МБ, %.1f сек", crf, last_size / 1024 / 1024, duration)
        if last_size <= MAX_OUTPUT_BYTES:
            return crf, last_size

    log.warning("Файл всё ещё больше %d МБ после сжатия", MAX_OUTPUT_BYTES // 1024 // 1024)
    return last_crf, last_size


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
