"""Диагностика окружения PWcam: python -m tools.check_env (или python tools/check_env.py)."""
from __future__ import annotations

import sys
from pathlib import Path

try:  # консоль Windows может быть в cp1251 — принудительно UTF-8, чтобы текст не ломался
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    ok = True
    print(f"Python: {sys.version.split()[0]}")

    try:
        import cv2
        import numpy as np  # noqa: F401
        print(f"OpenCV: {cv2.__version__}")
    except Exception as exc:  # noqa: BLE001
        print(f"OpenCV: НЕ УСТАНОВЛЕН ({exc})")
        ok = False

    try:
        import aiogram
        print(f"aiogram: {aiogram.__version__}")
    except Exception as exc:  # noqa: BLE001
        print(f"aiogram: НЕ УСТАНОВЛЕН ({exc})")
        ok = False

    from pwcam.processing import DEFAULT_MODEL_PATH, DEFAULT_POSE_MODEL_PATH, _find_binary

    for name in ("ffmpeg", "ffprobe"):
        try:
            print(f"{name}: {_find_binary(name)}")
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: НЕ НАЙДЕН ({exc})")
            ok = False

    if DEFAULT_MODEL_PATH.is_file():
        print(f"Модель YuNet: {DEFAULT_MODEL_PATH} ({DEFAULT_MODEL_PATH.stat().st_size // 1024} КБ)")
    else:
        print("Модель YuNet: не скачана — используется Haar-каскад (работает, но менее точно).")
        print("  Скачать: python tools/download_models.py")

    if DEFAULT_POSE_MODEL_PATH.is_file():
        print(
            f"Модель позы: {DEFAULT_POSE_MODEL_PATH} "
            f"({DEFAULT_POSE_MODEL_PATH.stat().st_size // 1024} КБ)"
        )
    else:
        print("Модель позы YOLOv8n-pose: не скачана — рендер костей недоступен.")
        print("  Скачать: python tools/download_models.py")

    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.is_file() and "BOT_TOKEN=" in env_file.read_text(encoding="utf-8", errors="ignore"):
        print(".env: найден")
    else:
        print(".env: не найден — скопируй .env.example в .env и вставь токен")

    print("\nИтог:", "всё готово" if ok else "есть проблемы — смотри список выше")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
