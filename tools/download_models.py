"""Скачивает модель YuNet для детекции лиц.

Запуск:  python tools/download_models.py
Обычно не нужен: бот сам скачивает модель при первом запуске, если её нет.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pwcam.processing import DEFAULT_MODEL_PATH, ensure_model  # noqa: E402


def main() -> int:
    result = ensure_model(DEFAULT_MODEL_PATH, timeout=60.0, force=True)
    if result is None:
        print(
            "Не удалось скачать модель YuNet. Бот сможет работать на Haar-каскадах, "
            "если у тебя OpenCV 4.x.",
            file=sys.stderr,
        )
        return 1
    print(f"Готово: {result} ({result.stat().st_size // 1024} КБ)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
