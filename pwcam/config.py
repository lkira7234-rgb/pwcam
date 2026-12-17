"""Настройки PWcam (читаются из переменных окружения / файла .env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    token: str
    model_path: Path
    temp_dir: Optional[Path] = None
    max_concurrent: int = 2
    cooldown_seconds: float = 5.0
    max_file_bytes: int = 20 * 1024 * 1024  # лимит Bot API на скачивание файлов


def load_settings() -> Settings:
    token = (os.environ.get("BOT_TOKEN") or "").strip()
    if not token:
        raise RuntimeError(
            "Не задан BOT_TOKEN. Скопируй .env.example в .env и вставь токен от @BotFather."
        )

    model_env = (os.environ.get("PWCAM_MODEL") or "").strip()
    model_path = Path(model_env) if model_env else BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"

    temp_env = (os.environ.get("PWCAM_TEMP_DIR") or "").strip()
    temp_dir = Path(temp_env) if temp_env else None
    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        token=token,
        model_path=model_path,
        temp_dir=temp_dir,
        max_concurrent=max(1, int(os.environ.get("PWCAM_MAX_CONCURRENT", "2"))),
        cooldown_seconds=max(0.0, float(os.environ.get("PWCAM_COOLDOWN", "5"))),
        max_file_bytes=20 * 1024 * 1024,
    )
