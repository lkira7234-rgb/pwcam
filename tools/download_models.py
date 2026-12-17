"""Скачивает модели PWcam: YuNet (лица) и YOLOv8n-pose (скелет).

Запуск:  python tools/download_models.py
Обычно не нужен: бот сам скачивает модель при первом запуске, если её нет.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pwcam.processing import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    DEFAULT_POSE_MODEL_PATH,
    ensure_model,
    ensure_pose_model,
)


def main() -> int:
    ok = True
    result = ensure_model(DEFAULT_MODEL_PATH, timeout=60.0, force=True)
    if result is None:
        print(
            "Не удалось скачать модель YuNet. Бот сможет работать на Haar-каскадах, "
            "если у тебя OpenCV 4.x.",
            file=sys.stderr,
        )
        ok = False
    else:
        print(f"YuNet: {result} ({result.stat().st_size // 1024} КБ)")

    pose = ensure_pose_model(DEFAULT_POSE_MODEL_PATH, timeout=180.0, force=False)
    if pose is None:
        print(
            "Не удалось скачать модель позы YOLOv8n-pose — рендер костей будет недоступен.",
            file=sys.stderr,
        )
        ok = False
    else:
        print(f"YOLOv8n-pose: {pose} ({pose.stat().st_size // 1024} КБ)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
