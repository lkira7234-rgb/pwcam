"""Telegram-бот PWcam: принимает видео, возвращает кружочек с закрытыми лицами."""

from __future__ import annotations

import argparse
import asyncio
import logging
import shutil
import time
from pathlib import Path
from typing import Optional

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatAction, ChatType, ParseMode
from aiogram.exceptions import TelegramAPIError, TelegramUnauthorizedError
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InlineQuery,
    InlineQueryResultArticle,
    InputTextMessageContent,
    LinkPreviewOptions,
    Message,
)

from .config import Settings, load_settings
from .processing import (
    OUTPUT_SIZE,
    ProcessingError,
    cleanup_stale_dirs,
    ensure_model,
    make_workdir,
    process_video,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Тексты
# --------------------------------------------------------------------------- #

START_TEXT = (
    "🔒 <b>PWcam</b> — превращаю видео в кружочек и закрываю лица чёрными квадратами.\n\n"
    "<b>Как это работает</b>\n"
    "1. Отправь мне видео, кружочек, GIF или видео-файл (до 20 МБ, до 59 секунд).\n"
    "2. Я найду все лица, закрою их чёрными квадратами и верну готовый кружочек — "
    "настоящий video note.\n"
    "3. Пересылай кружочек друзьям.\n\n"
    "🔐 Исходник и временные файлы удаляются сразу после обработки.\n\n"
    "<b>В группе</b>\n"
    "Добавь меня в чат и отправь видео <b>ответом на моё сообщение</b> "
    "(или упомяни меня в подписи) — я пришлю кружочек в чат.\n\n"
    "/help — подробная инструкция"
)

HELP_TEXT = (
    "<b>PWcam — справка</b>\n\n"
    "• <b>Что можно отправить:</b> видео, видео-кружочек (video note), GIF или файл "
    "с видео (mp4/mov/webm). Ограничения Telegram для ботов: до 20 МБ и до 59 секунд — "
    "более длинное видео я обрежу до 59 секунд.\n"
    "• <b>Что получишь:</b> квадратный кружочек 1:1 (H.264, со звуком), который Telegram "
    "показывает как video note. Все лица на видео закрываются чёрными квадратами; "
    "квадраты следят за движениями головы и работают сразу для нескольких лиц.\n"
    "• <b>Группы:</b> отправь видео ответом на сообщение бота или упомяни @{username} "
    "в подписи. Если бот не видит видео в группе — выключи privacy mode в @BotFather "
    "(/setprivacy → Disable).\n"
    "• <b>Инлайн-режим:</b> набери @{username} в любом чате — я подскажу, как получить "
    "кружочек и дам кнопку для перехода в бота. Telegram не передаёт ботам видео, "
    "записанные прямо из инлайн-строки, поэтому сама обработка происходит в чате со мной.\n"
    "• <b>Приватность:</b> файлы хранятся только во временной папке на время обработки "
    "и удаляются сразу после отправки кружочка.\n\n"
    "Команды: /start, /help"
)

ERROR_TOO_BIG = (
    "⚠️ Файл больше 20 МБ — Telegram не даёт ботам скачивать такие файлы. "
    "Пришли видео покороче или сожми его."
)
ERROR_BUSY = "⏳ У тебя уже обрабатывается одно видео. Дождись кружочка и отправь следующее."
ERROR_COOLDOWN = "⏳ Секунду, я ещё не отошёл от предыдущего видео. Попробуй чуть позже."
ERROR_NO_FFMPEG = (
    "⚠️ Обработка видео временно недоступна: на сервере не установлен ffmpeg. "
    "Сообщи администратору бота."
)


def _extract_media(message: Message) -> Optional[tuple[str, Optional[int], str]]:
    """Возвращает (file_id, file_size, вид медиа) или None."""
    if message.video:
        return message.video.file_id, message.video.file_size, "video"
    if message.video_note:
        return message.video_note.file_id, message.video_note.file_size, "video_note"
    if message.animation:
        return message.animation.file_id, message.animation.file_size, "animation"
    if message.document and (message.document.mime_type or "").startswith("video/"):
        return message.document.file_id, message.document.file_size, "document"
    return None


# --------------------------------------------------------------------------- #
# Роутер
# --------------------------------------------------------------------------- #

def create_router(settings: Settings) -> Router:
    router = Router(name="pwcam")
    semaphore = asyncio.Semaphore(settings.max_concurrent)
    busy_users: set[int] = set()
    cooldowns: dict[int, float] = {}

    def _is_addressed_to_bot(message: Message, bot_user) -> bool:
        if message.chat.type == ChatType.PRIVATE:
            return True
        reply = message.reply_to_message
        if reply is not None and reply.from_user is not None and reply.from_user.id == bot_user.id:
            return True
        text = f"{message.caption or ''} {message.text or ''}".lower()
        username = (bot_user.username or "").lower()
        return bool(username) and f"@{username}" in text

    async def _show_error(message: Message, status: Optional[Message], text: str) -> None:
        if status is not None:
            try:
                await status.edit_text(text)
                return
            except TelegramAPIError:
                pass
        try:
            await message.reply(text)
        except TelegramAPIError:
            log.warning("Не удалось сообщить об ошибке в чат %s", message.chat.id, exc_info=True)

    # ------------------------------------------------------------------ /start
    @router.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        await message.answer(START_TEXT, link_preview_options=LinkPreviewOptions(is_disabled=True))

    # ------------------------------------------------------------------- /help
    @router.message(Command("help"))
    async def cmd_help(message: Message, bot: Bot) -> None:
        me = await bot.me()
        text = HELP_TEXT.format(username=me.username or "bot")
        await message.answer(text, link_preview_options=LinkPreviewOptions(is_disabled=True))

    # ------------------------------------------------------- видео / кружочки
    @router.message(F.video | F.video_note | F.animation | F.document)
    async def handle_media(message: Message, bot: Bot) -> None:
        media = _extract_media(message)
        if media is None:
            return
        if message.from_user is not None and message.from_user.is_bot:
            return

        me = await bot.me()
        if not _is_addressed_to_bot(message, me):
            return

        file_id, file_size, kind = media
        log.info(
            "Видео от %s (чат %s, тип %s, %.1f МБ)",
            message.from_user.id if message.from_user else "?",
            message.chat.id,
            kind,
            (file_size or 0) / 1024 / 1024,
        )

        if file_size is not None and file_size > settings.max_file_bytes:
            await message.reply(ERROR_TOO_BIG)
            return

        user_key = message.from_user.id if message.from_user else message.chat.id
        now = time.monotonic()
        if user_key in busy_users:
            await message.reply(ERROR_BUSY)
            return
        last = cooldowns.get(user_key)
        if last is not None and now - last < settings.cooldown_seconds:
            await message.reply(ERROR_COOLDOWN)
            return

        busy_users.add(user_key)
        workdir: Optional[Path] = None
        status: Optional[Message] = None
        status_state = {"active": False, "message": None, "last_edit": 0.0}
        try:
            workdir = make_workdir(settings.temp_dir)
            status = await message.reply("⏳ Обрабатываю видео: ищу лица и собираю кружочек…")
            status_state["message"] = status
            status_state["active"] = True

            try:
                await bot.send_chat_action(message.chat.id, ChatAction.UPLOAD_VIDEO_NOTE)
            except TelegramAPIError:
                pass

            src = workdir / "input"
            dst = workdir / "note.mp4"
            try:
                await bot.download(file_id, destination=src, timeout=180)
            except TelegramAPIError as exc:
                log.warning("Не удалось скачать файл: %s", exc)
                await _show_error(message, status, "⚠️ Не удалось скачать видео из Telegram. Попробуй отправить ещё раз.")
                return

            loop = asyncio.get_running_loop()

            async def _progress(value: float) -> None:
                if not status_state["active"] or status_state["message"] is None:
                    return
                now_edit = time.monotonic()
                if now_edit - status_state["last_edit"] < 2.5 and value < 0.99:
                    return
                status_state["last_edit"] = now_edit
                try:
                    await status_state["message"].edit_text(
                        f"⏳ Обрабатываю видео… {int(round(value * 100))}%"
                    )
                except TelegramAPIError:
                    pass

            def progress_cb(value: float) -> None:
                try:
                    asyncio.run_coroutine_threadsafe(_progress(value), loop)
                except RuntimeError:
                    pass  # цикл уже закрывается

            try:
                async with semaphore:
                    duration = await asyncio.to_thread(
                        process_video,
                        src,
                        dst,
                        workdir,
                        model_path=settings.model_path,
                        progress=progress_cb,
                    )
            except ProcessingError as exc:
                if "ffmpeg" in str(exc):
                    log.error("Проблема с ffmpeg: %s", exc)
                    await _show_error(message, status, ERROR_NO_FFMPEG)
                else:
                    await _show_error(message, status, f"⚠️ {exc}")
                return

            status_state["active"] = False
            try:
                await bot.send_chat_action(message.chat.id, ChatAction.UPLOAD_VIDEO_NOTE)
            except TelegramAPIError:
                pass

            # Не отправляем кружок ответом на исходник: в шапке ответа Telegram показал бы
            # превью оригинального видео с открытым лицом.
            kwargs = {"request_timeout": 180}
            if message.message_thread_id is not None:
                kwargs["message_thread_id"] = message.message_thread_id
            sent = await bot.send_video_note(
                chat_id=message.chat.id,
                video_note=FSInputFile(dst, filename="pwcam.mp4"),
                duration=max(1, int(round(duration))),
                length=OUTPUT_SIZE,
                **kwargs,
            )
            log.info("Кружок отправлен в чат %s (%.1f сек)", message.chat.id, duration)

            status_state["active"] = False
            if status is not None:
                try:
                    await bot.delete_message(chat_id=status.chat.id, message_id=status.message_id)
                except TelegramAPIError:
                    pass
            status_state["message"] = None
            _ = sent

        except Exception:  # noqa: BLE001
            log.exception("Ошибка при обработке видео")
            status_state["active"] = False
            await _show_error(
                message,
                status,
                "⚠️ Что-то пошло не так при обработке видео. Попробуй отправить его ещё раз.",
            )
        finally:
            status_state["active"] = False
            busy_users.discard(user_key)
            cooldowns[user_key] = time.monotonic()
            if workdir is not None:
                shutil.rmtree(workdir, ignore_errors=True)

    # ----------------------------------------------------------- инлайн-режим
    @router.inline_query()
    async def handle_inline(query: InlineQuery, bot: Bot) -> None:
        me = await bot.me()
        username = me.username or "bot"
        url = f"https://t.me/{username}"
        results = [
            InlineQueryResultArticle(
                id="pwcam-howto",
                title="PWcam — кружочек с закрытыми лицами",
                description="Открыть бота и отправить видео — верну кружок",
                input_message_content=InputTextMessageContent(
                    message_text=(
                        "🔒 <b>PWcam</b> превращает видео в кружочек и закрывает лица "
                        "чёрными квадратами.\n\n"
                        "Открой бота, отправь видео — получишь готовый кружочек.\n"
                        f"👉 {url}"
                    ),
                    link_preview_options=LinkPreviewOptions(
                        url=url,
                        prefer_large_media=True,
                        show_above_text=True,
                    ),
                ),
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[[InlineKeyboardButton(text="Открыть PWcam", url=url)]]
                ),
            )
        ]
        await query.answer(results, cache_time=0, is_personal=True)

    return router


# --------------------------------------------------------------------------- #
# Точка входа
# --------------------------------------------------------------------------- #

async def main() -> None:
    parser = argparse.ArgumentParser(description="PWcam: локальный long polling")
    parser.add_argument(
        "--take-over",
        action="store_true",
        help="снять активный webhook (остановит хостинг) и запустить локальный polling",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("aiogram.event").setLevel(logging.WARNING)

    settings = load_settings()
    removed = cleanup_stale_dirs(settings.temp_dir)
    if removed:
        log.info("Удалено старых временных папок: %d", removed)

    model = ensure_model(settings.model_path)
    if model is None:
        log.warning("Модель YuNet недоступна — будет использован Haar-каскад (OpenCV 4.x)")
    else:
        log.info("Детектор лиц: YuNet (%s)", model)

    bot = Bot(
        token=settings.token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()
    dp.include_router(create_router(settings))

    try:
        me = await bot.me()
        if args.take_over:
            await bot.delete_webhook(drop_pending_updates=True)
        else:
            info = await bot.get_webhook_info()
            if info.url:
                log.error(
                    "У бота уже установлен webhook: %s. Похоже, PWcam работает на хостинге, "
                    "поэтому локальный запуск остановлен, чтобы его не отключить. "
                    "Если нужен локальный polling вместо хостинга, запусти: "
                    "python -m pwcam.bot --take-over",
                    info.url,
                )
                raise SystemExit(1)
        log.info("PWcam запущен: @%s", me.username)
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    except TelegramUnauthorizedError as exc:
        log.error("Telegram отклонил BOT_TOKEN — проверь токен в .env (%s)", exc)
        raise SystemExit(1) from exc
    finally:
        await bot.session.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
