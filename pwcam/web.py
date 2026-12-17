"""Webhook-режим PWcam для хостинга (Render, Fly.io, VPS и т.п.).

Запуск:  python -m pwcam.web
Переменные окружения:
  BOT_TOKEN            — токен бота (обязательно)
  RENDER_EXTERNAL_URL  — Render подставляет сам (https://<service>.onrender.com)
  PWCAM_PUBLIC_URL     — публичный URL, если хостинг не Render
  PORT                 — порт HTTP-сервера (Render подставляет сам)
  PWCAM_WEBHOOK_SECRET — секрет webhook (по умолчанию выводится из BOT_TOKEN)

Схема: Telegram присылает update на POST /webhook, сервер сразу отвечает 200,
а обработка (скачивание видео, детекция лиц, ffmpeg) идёт в фоновой задаче.
Так Telegram не ждёт минутами и не присылает дубли.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import signal
import time
from typing import Set

from aiohttp import web
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import Update

from .bot import create_router
from .config import load_settings
from .processing import cleanup_stale_dirs, ensure_model, ensure_pose_model

log = logging.getLogger(__name__)

WEBHOOK_PATH = os.environ.get("PWCAM_WEBHOOK_PATH", "/webhook")


def webhook_secret(token: str) -> str:
    """Стабильный секрет webhook, не требующий отдельной настройки."""
    return hashlib.sha256(("pwcam-webhook:" + token).encode()).hexdigest()[:32]


async def _set_webhook(bot: Bot, url: str, secret: str, allowed_updates: list[str]) -> bool:
    for attempt in range(1, 7):
        try:
            await bot.set_webhook(
                url=url,
                secret_token=secret,
                drop_pending_updates=False,
                allowed_updates=allowed_updates,
                max_connections=10,
            )
            log.info("Webhook установлен: %s", url)
            return True
        except Exception as exc:  # noqa: BLE001
            delay = min(30, 2 ** attempt)
            log.warning(
                "Не удалось установить webhook (попытка %d): %s. Повтор через %d с",
                attempt, exc, delay,
            )
            await asyncio.sleep(delay)
    log.error("Webhook не установлен — бот не будет получать сообщения")
    return False


def create_app(bot: Bot, dp: Dispatcher, secret: str) -> tuple[web.Application, Set[asyncio.Task]]:
    app = web.Application()
    seen: dict[int, float] = {}
    tasks: Set[asyncio.Task] = set()

    async def health(_request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "service": "pwcam"})

    async def webhook(request: web.Request) -> web.Response:
        if request.headers.get("X-Telegram-Bot-Api-Secret-Token", "") != secret:
            raise web.HTTPForbidden(text="forbidden")
        try:
            payload = await request.json()
            update = Update.model_validate(payload)
        except Exception:  # noqa: BLE001
            log.warning("Некорректный update от Telegram", exc_info=True)
            return web.json_response({"ok": False, "error": "bad update"}, status=400)

        now = time.monotonic()
        if update.update_id in seen:
            # Telegram мог повторить доставку, пока инстанс просыпался.
            return web.json_response({"ok": True, "duplicate": True})
        seen[update.update_id] = now
        if len(seen) > 500:
            cutoff = now - 900
            for key, ts in list(seen.items()):
                if ts < cutoff:
                    seen.pop(key, None)

        async def _run() -> None:
            try:
                await dp.feed_update(bot, update)
            except Exception:  # noqa: BLE001
                log.exception("Ошибка обработки update %s", update.update_id)

        task = asyncio.create_task(_run())
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return web.json_response({"ok": True})

    app.router.add_get("/", health)
    app.router.add_get("/health", health)
    app.router.add_post(WEBHOOK_PATH, webhook)
    return app, tasks


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("aiogram.event").setLevel(logging.WARNING)

    settings = load_settings()
    removed = cleanup_stale_dirs(settings.temp_dir)
    if removed:
        log.info("Удалено старых временных папок: %d", removed)
    if ensure_model(settings.model_path) is None:
        log.warning("Модель YuNet недоступна — используется Haar (если есть в OpenCV)")
    pose_model = ensure_pose_model(settings.pose_model_path)
    if pose_model is None:
        log.warning("Модель позы YOLOv8n-pose недоступна — рендер костей будет отключён")
    else:
        log.info("Модель позы: %s", pose_model)

    bot = Bot(token=settings.token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()
    dp.include_router(create_router(settings))

    allowed_updates = dp.resolve_used_update_types()
    secret = os.environ.get("PWCAM_WEBHOOK_SECRET") or webhook_secret(settings.token)
    base_url = (
        os.environ.get("RENDER_EXTERNAL_URL")
        or os.environ.get("PWCAM_PUBLIC_URL")
        or ""
    ).rstrip("/")
    port = int(os.environ.get("PORT", "8080"))

    if base_url:
        log.info("Webhook будет установлен на %s%s", base_url, WEBHOOK_PATH)
    else:
        log.warning(
            "RENDER_EXTERNAL_URL/PWCAM_PUBLIC_URL не задан — webhook не установлен. "
            "Задай публичный URL сервиса."
        )

    app, tasks = create_app(bot, dp, secret)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    log.info("PWcam слушает 0.0.0.0:%d (health: /, webhook: %s)", port, WEBHOOK_PATH)

    # Сначала поднимаем HTTP-сервер, потом регистрируем webhook: так обновления,
    # которые разбудят заснувший инстанс Render, не потеряются.
    if base_url:
        await _set_webhook(bot, base_url + WEBHOOK_PATH, secret, allowed_updates)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass  # Windows: Ctrl+C обрабатывается через KeyboardInterrupt

    try:
        await stop.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        log.info("Останавливаюсь…")
        for task in list(tasks):
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await runner.cleanup()
        await bot.session.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
