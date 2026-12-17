"""Telegram-бот PWcam: принимает видео, возвращает кружочек с закрытыми лицами."""

from __future__ import annotations

import argparse
import asyncio
import html
import logging
import secrets
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatAction, ChatType, ParseMode
from aiogram.exceptions import TelegramAPIError, TelegramUnauthorizedError
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InlineQuery,
    InlineQueryResultArticle,
    InputTextMessageContent,
    LinkPreviewOptions,
    Message,
    ReplyParameters,
)

from .config import Settings, load_settings
from .processing import (
    OUTPUT_SIZE,
    ProcessingCancelled,
    ProcessingError,
    ProcessingResult,
    cleanup_stale_dirs,
    ensure_model,
    ensure_pose_model,
    make_workdir,
    process_video,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Тексты
# --------------------------------------------------------------------------- #

START_TEXT = (
    "🔒 <b>PWcam</b> — превращаю видео в кружочек: закрываю лица чёрными квадратами, "
    "рисую кости (скелет) поверх человека и могу размывать кровь/расчленёнку.\n\n"
    "<b>Как это работает</b>\n"
    "1. Отправь мне видео, кружочек, GIF или видео-файл (до 20 МБ, до 59 секунд).\n"
    "2. Я покажу прогресс — обработку можно отменить кнопкой «Отменить».\n"
    "3. В конце пришлю готовый кружочек (video note) и короткий отчёт: лица, кости, кровь, время, размер.\n\n"
    "{bones}\n"
    "{gore}\n"
    "Переключить: /bones on | /bones off · /gore on | /gore off\n\n"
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
    "показывает как video note. Все лица закрываются чёрными квадратами и отслеживаются "
    "при движении головы.\n"
    "• <b>Кости:</b> в включённом режиме поверх людей рисуется скелет из 17 точек — "
    "как арматура в 3D-редакторе. Левая сторона голубая, правая оранжевая, корпус светлый. "
    "Кости рисуются до чёрных квадратов, поэтому лицо остаётся полностью закрытым.\n"
    "• <b>Кровь/расчленёнка:</b> режим <code>/gore on</code> находит красно-бордовые участки "
    "(кровь, открытые ткани), расширяет их границы и сильно размывает/пикселизует. Если таких "
    "участков много, размывается весь кадр. Это цветовая эвристика: красная одежда, губы, огонь "
    "тоже могут попасть под блюр, поэтому режим по умолчанию выключен.\n"
    "• <b>Прогресс и отмена:</b> во время обработки под видео появляется сообщение с этапом "
    "и кнопкой «Отменить». Отменить можно также командой /cancel.\n"
    "• <b>Отчёт:</b> после отправки кружочка пришлю, сколько лиц и людей было в кадре, "
    "сколько кадров с костями и с кровью, итоговый размер и время обработки.\n"
    "• <b>Группы:</b> отправь видео ответом на сообщение бота или упомяни @{username} "
    "в подписи. Если бот не видит видео в группе — выключи privacy mode в @BotFather "
    "(/setprivacy → Disable).\n"
    "• <b>Инлайн-режим:</b> набери @{username} в любом чате — я подскажу, как получить "
    "кружочек и дам кнопку для перехода в бота. Telegram не передаёт ботам видео, "
    "записанные прямо из инлайн-строки, поэтому сама обработка происходит в чате со мной.\n"
    "• <b>Приватность:</b> файлы хранятся только во временной папке на время обработки "
    "и удаляются сразу после отправки кружочка.\n\n"
    "{bones}\n"
    "{gore}\n"
    "Команды: /start, /help, /bones on|off, /gore on|off, /cancel"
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
ERROR_CANCEL_OWNER = "Отменить может только автор видео."
ERROR_CANCEL_NONE = "Сейчас нечего отменять."

CANCEL_CALLBACK_PREFIX = "pwcam:cancel:"
BONES_CALLBACK_PREFIX = "pwcam:bones:"
GORE_CALLBACK_PREFIX = "pwcam:gore:"
EMPTY_MARKUP = InlineKeyboardMarkup(inline_keyboard=[])


@dataclass
class _Job:
    id: str
    owner_id: Optional[int]
    chat_id: int
    skeleton: bool
    gore: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    status: Optional[Message] = None
    active: bool = True
    accepting_progress: bool = False
    uploading: bool = False
    stage: str = ""
    last_edit: float = 0.0
    started_at: float = field(default_factory=time.monotonic)
    markup: Optional[InlineKeyboardMarkup] = None


def _bones_state(enabled: bool) -> str:
    if enabled:
        return "🦴 Рендер костей сейчас: <b>включён</b>."
    return "🦴 Рендер костей сейчас: <b>выключен</b>."


def _gore_state(enabled: bool) -> str:
    if enabled:
        return "🩸 Блюр крови/расчленёнки сейчас: <b>включён</b>."
    return "🩸 Блюр крови/расчленёнки сейчас: <b>выключен</b>."


def _cancel_markup(job_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="✖️ Отменить", callback_data=CANCEL_CALLBACK_PREFIX + job_id)]
        ]
    )


_STAGE_LABELS = {
    "init": "Обрабатываю видео",
    "analyze": "Обрабатываю видео",
    "encode": "Кодирую кружочек",
}


def _render_progress(
    label: str,
    pct: int,
    detail: str,
    elapsed: float,
    skeleton_enabled: bool,
    gore_enabled: bool = False,
) -> str:
    pct = max(0, min(100, int(pct)))
    filled = int(round(pct / 10.0))
    bar = "▰" * filled + "▱" * (10 - filled)
    lines = [
        f"🎬 <b>PWcam</b> · {label}",
        f"{bar} {pct}%",
    ]
    if detail:
        lines.append(f"<i>{html.escape(detail)}</i>")
    modes = f"🦴 кости {'вкл' if skeleton_enabled else 'выкл'}"
    if gore_enabled:
        modes += " · 🩸 кровь вкл"
    lines.append(f"⏱ {elapsed:.0f} с · {modes}")
    return "\n".join(lines)


def _render_report(result: ProcessingResult, total_elapsed: float) -> str:
    lines = ["✅ <b>Готово!</b>"]
    lines.append(f"🎞 Длительность: <b>{result.duration:.1f} с</b>")
    lines.append(f"📦 Размер: <b>{result.output_bytes / 1024 / 1024:.2f} МБ</b>")
    if result.faces_max:
        lines.append(f"👤 Лиц в кадре: <b>до {result.faces_max}</b> — закрыты квадратами")
    else:
        lines.append("👤 Лица не найдены — кружочек без чёрных квадратов")
    if result.skeleton_requested:
        if not result.skeleton_ok:
            lines.append("🦴 Кости: недоступны (модель позы не загрузилась)")
        elif result.persons_max:
            lines.append(
                f"🦴 Кости: <b>до {result.persons_max} чел.</b> · кадров со скелетом: "
                f"{result.skeleton_frames}/{result.frames}"
            )
        else:
            lines.append("🦴 Кости: человек в кадре не найден")
    else:
        lines.append("🦴 Кости: выключены (включить: /bones on)")
    if result.gore_requested:
        if not result.gore_ok:
            lines.append("🩸 Кровь/расчленёнка: недоступно")
        elif result.gore_frames:
            line = (
                f"🩸 Кровь/расчленёнка: скрыто кадров <b>{result.gore_frames}</b>"
                f"/{result.frames} · областей до <b>{result.gore_regions_max}</b>"
            )
            if result.gore_full_frames:
                line += f" · полностью размыто: {result.gore_full_frames}"
            lines.append(line)
        else:
            lines.append("🩸 Кровь/расчленёнка: не найдено")
    else:
        lines.append("🩸 Кровь/расчленёнка: выключено (включить: /gore on)")
    lines.append(
        f"🛠 Обработка: <b>{result.elapsed:.1f} с</b> · всего: {total_elapsed:.1f} с"
    )
    return "\n".join(lines)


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
    jobs: dict[str, _Job] = {}
    active_jobs: dict[int, _Job] = {}
    skeleton_prefs: dict[int, bool] = {}
    gore_prefs: dict[int, bool] = {}

    def _bones_enabled(chat_id: int) -> bool:
        return bool(skeleton_prefs.get(chat_id, settings.skeleton_default))

    def _gore_enabled(chat_id: int) -> bool:
        return bool(gore_prefs.get(chat_id, settings.gore_default))

    def _is_addressed_to_bot(message: Message, bot_user) -> bool:
        if message.chat.type == ChatType.PRIVATE:
            return True
        reply = message.reply_to_message
        if reply is not None and reply.from_user is not None and reply.from_user.id == bot_user.id:
            return True
        text = f"{message.caption or ''} {message.text or ''}".lower()
        username = (bot_user.username or "").lower()
        return bool(username) and f"@{username}" in text

    async def _edit_status(status: Optional[Message], text: str) -> None:
        if status is None:
            return
        try:
            await status.edit_text(text, reply_markup=EMPTY_MARKUP)
        except TelegramAPIError:
            pass

    async def _show_error(message: Message, status: Optional[Message], text: str) -> None:
        if status is not None:
            try:
                await status.edit_text(text, reply_markup=EMPTY_MARKUP)
                return
            except TelegramAPIError:
                pass
        try:
            await message.reply(text)
        except TelegramAPIError:
            log.warning("Не удалось сообщить об ошибке в чат %s", message.chat.id, exc_info=True)

    async def _apply_progress(job: _Job, stage: str, value: float, detail: str) -> None:
        if not job.active or job.uploading or job.cancel_event.is_set() or job.status is None:
            return
        now = time.monotonic()
        if stage == job.stage and now - job.last_edit < 1.5 and value < 0.999:
            return
        job.stage = stage
        job.last_edit = now
        label = _STAGE_LABELS.get(stage, "Обрабатываю видео")
        pct = int(round(max(0.0, min(1.0, value)) * 100))
        text = _render_progress(label, pct, detail, now - job.started_at, job.skeleton, job.gore)
        try:
            await job.status.edit_text(text, reply_markup=_cancel_markup(job.id))
        except TelegramAPIError:
            pass

    async def _request_cancel(job: _Job) -> tuple[bool, str]:
        if not job.active:
            return False, "Обработка уже завершена."
        if job.cancel_event.is_set():
            return True, "Уже отменяю…"
        if job.uploading:
            return False, "Кружочек уже отправляется — отменить нельзя."
        job.cancel_event.set()
        await _edit_status(job.status, "🛑 <b>Отменяю…</b>")
        return True, "Отменяю…"

    # ------------------------------------------------------------------ /start
    @router.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        text = START_TEXT.format(
            bones=_bones_state(_bones_enabled(message.chat.id)),
            gore=_gore_state(_gore_enabled(message.chat.id)),
        )
        await message.answer(text, link_preview_options=LinkPreviewOptions(is_disabled=True))

    # ------------------------------------------------------------------- /help
    @router.message(Command("help"))
    async def cmd_help(message: Message, bot: Bot) -> None:
        me = await bot.me()
        text = HELP_TEXT.format(
            username=me.username or "bot",
            bones=_bones_state(_bones_enabled(message.chat.id)),
            gore=_gore_state(_gore_enabled(message.chat.id)),
        )
        await message.answer(
            text,
            link_preview_options=LinkPreviewOptions(is_disabled=True),
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(text="🦴 Кости: вкл", callback_data=f"{BONES_CALLBACK_PREFIX}on"),
                        InlineKeyboardButton(text="🦴 Кости: выкл", callback_data=f"{BONES_CALLBACK_PREFIX}off"),
                    ],
                    [
                        InlineKeyboardButton(text="🩸 Кровь: вкл", callback_data=f"{GORE_CALLBACK_PREFIX}on"),
                        InlineKeyboardButton(text="🩸 Кровь: выкл", callback_data=f"{GORE_CALLBACK_PREFIX}off"),
                    ],
                ]
            ),
        )

    # ------------------------------------------------------------------ /bones
    @router.message(Command("bones"))
    async def cmd_bones(message: Message) -> None:
        parts = (message.text or "").split(maxsplit=1)
        arg = parts[1].strip().lower() if len(parts) > 1 else ""
        chat_id = message.chat.id
        if not arg:
            await message.reply(
                f"{_bones_state(_bones_enabled(chat_id))}\n"
                "Переключить: <code>/bones on</code> или <code>/bones off</code>"
            )
            return
        if arg in ("on", "вкл", "1", "true", "yes", "да"):
            skeleton_prefs[chat_id] = True
            await message.reply(
                "🦴 Рендер костей <b>включён</b>. Пришли видео — нарисую скелет поверх человека."
            )
            return
        if arg in ("off", "выкл", "0", "false", "no", "нет"):
            skeleton_prefs[chat_id] = False
            await message.reply("🦴 Рендер костей <b>выключен</b>. Лица по-прежнему закрываю квадратами.")
            return
        await message.reply("Не понял команду. Используй: <code>/bones on</code> или <code>/bones off</code>")

    @router.callback_query(F.data.startswith(BONES_CALLBACK_PREFIX))
    async def handle_bones_callback(callback: CallbackQuery) -> None:
        data = callback.data or ""
        action = data[len(BONES_CALLBACK_PREFIX):]
        if action not in ("on", "off"):
            await callback.answer()
            return
        enabled = action == "on"
        if isinstance(callback.message, Message):
            skeleton_prefs[callback.message.chat.id] = enabled
            try:
                await callback.message.edit_reply_markup(
                    reply_markup=InlineKeyboardMarkup(
                        inline_keyboard=[
                            [
                                InlineKeyboardButton(text="🦴 Кости: вкл", callback_data=f"{BONES_CALLBACK_PREFIX}on"),
                                InlineKeyboardButton(text="🦴 Кости: выкл", callback_data=f"{BONES_CALLBACK_PREFIX}off"),
                            ],
                            [
                                InlineKeyboardButton(text="🩸 Кровь: вкл", callback_data=f"{GORE_CALLBACK_PREFIX}on"),
                                InlineKeyboardButton(text="🩸 Кровь: выкл", callback_data=f"{GORE_CALLBACK_PREFIX}off"),
                            ],
                        ]
                    )
                )
            except TelegramAPIError:
                pass
        else:
            skeleton_prefs[callback.from_user.id] = enabled
        text = "🦴 Рендер костей включён." if enabled else "🦴 Рендер костей выключен."
        await callback.answer(text)

    # ------------------------------------------------------------------- /gore
    @router.message(Command("gore", "blood"))
    async def cmd_gore(message: Message) -> None:
        parts = (message.text or "").split(maxsplit=1)
        arg = parts[1].strip().lower() if len(parts) > 1 else ""
        chat_id = message.chat.id
        if not arg:
            await message.reply(
                f"{_gore_state(_gore_enabled(chat_id))}\n"
                "Переключить: <code>/gore on</code> или <code>/gore off</code>"
            )
            return
        if arg in ("on", "вкл", "1", "true", "yes", "да"):
            gore_prefs[chat_id] = True
            await message.reply(
                "🩸 Блюр крови/расчленёнки <b>включён</b>. Найду красно-бордовые участки "
                "и сильно размою их; при большой площади размою весь кадр."
            )
            return
        if arg in ("off", "выкл", "0", "false", "no", "нет"):
            gore_prefs[chat_id] = False
            await message.reply("🩸 Блюр крови/расчленёнки <b>выключен</b>.")
            return
        await message.reply("Не понял команду. Используй: <code>/gore on</code> или <code>/gore off</code>")

    @router.callback_query(F.data.startswith(GORE_CALLBACK_PREFIX))
    async def handle_gore_callback(callback: CallbackQuery) -> None:
        action = (callback.data or "")[len(GORE_CALLBACK_PREFIX):]
        if action not in ("on", "off"):
            await callback.answer()
            return
        enabled = action == "on"
        if isinstance(callback.message, Message):
            gore_prefs[callback.message.chat.id] = enabled
            try:
                await callback.message.edit_reply_markup(
                    reply_markup=InlineKeyboardMarkup(
                        inline_keyboard=[
                            [
                                InlineKeyboardButton(text="🦴 Кости: вкл", callback_data=f"{BONES_CALLBACK_PREFIX}on"),
                                InlineKeyboardButton(text="🦴 Кости: выкл", callback_data=f"{BONES_CALLBACK_PREFIX}off"),
                            ],
                            [
                                InlineKeyboardButton(text="🩸 Кровь: вкл", callback_data=f"{GORE_CALLBACK_PREFIX}on"),
                                InlineKeyboardButton(text="🩸 Кровь: выкл", callback_data=f"{GORE_CALLBACK_PREFIX}off"),
                            ],
                        ]
                    )
                )
            except TelegramAPIError:
                pass
        else:
            gore_prefs[callback.from_user.id] = enabled
        text = "🩸 Блюр крови включён." if enabled else "🩸 Блюр крови выключен."
        await callback.answer(text)

    # ----------------------------------------------------------------- /cancel
    @router.message(Command("cancel"))
    async def cmd_cancel(message: Message) -> None:
        user_key = message.from_user.id if message.from_user else message.chat.id
        job = active_jobs.get(user_key)
        if job is None or not job.active:
            other = any(j.active and j.chat_id == message.chat.id for j in jobs.values())
            await message.reply(ERROR_CANCEL_OWNER if other else ERROR_CANCEL_NONE)
            return
        if job.owner_id is not None and message.from_user is not None and message.from_user.id != job.owner_id:
            await message.reply(ERROR_CANCEL_OWNER)
            return
        ok, text = await _request_cancel(job)
        if ok:
            await message.reply("🛑 Отменяю обработку…" if not job.uploading else text)
        else:
            await message.reply(text)

    # -------------------------------------------------------------- callbacks
    @router.callback_query(F.data.startswith(CANCEL_CALLBACK_PREFIX))
    async def handle_cancel_callback(callback: CallbackQuery) -> None:
        job_id = (callback.data or "")[len(CANCEL_CALLBACK_PREFIX):]
        job = jobs.get(job_id)
        if job is None or not job.active:
            await callback.answer("Обработка уже завершена.", show_alert=False)
            return
        if job.owner_id is not None and callback.from_user.id != job.owner_id:
            await callback.answer(ERROR_CANCEL_OWNER, show_alert=True)
            return
        ok, text = await _request_cancel(job)
        try:
            await callback.answer(text, show_alert=not ok)
        except TelegramAPIError:
            pass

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
        job: Optional[_Job] = None
        try:
            workdir = make_workdir(settings.temp_dir)
            bones = _bones_enabled(message.chat.id)
            gore = _gore_enabled(message.chat.id)
            job_id = secrets.token_hex(5)
            job = _Job(
                id=job_id,
                owner_id=message.from_user.id if message.from_user else None,
                chat_id=message.chat.id,
                skeleton=bones,
                gore=gore,
            )
            initial = _render_progress(
                "Обрабатываю видео", 0, "Скачиваю видео из Telegram", 0.0, bones, gore
            )
            status = await message.reply(initial, reply_markup=_cancel_markup(job_id))
            job.status = status
            job.stage = "init"
            job.last_edit = time.monotonic()
            jobs[job_id] = job
            active_jobs[user_key] = job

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
                job.active = False
                await _show_error(
                    message, status, "⚠️ Не удалось скачать видео из Telegram. Попробуй отправить ещё раз."
                )
                return

            if job.cancel_event.is_set():
                job.active = False
                log.info("Обработка отменена пользователем %s до старта", user_key)
                await _edit_status(status, "❌ <b>Обработка отменена.</b> Временные файлы удалены.")
                return

            loop = asyncio.get_running_loop()
            last_emit = {"t": 0.0, "stage": ""}

            def progress_cb(stage: str, value: float, detail: str = "") -> None:
                now_emit = time.monotonic()
                if (
                    stage == last_emit["stage"]
                    and now_emit - last_emit["t"] < 0.8
                    and value < 0.999
                ):
                    return
                last_emit["t"] = now_emit
                last_emit["stage"] = stage
                try:
                    asyncio.run_coroutine_threadsafe(_apply_progress(job, stage, value, detail), loop)
                except RuntimeError:
                    pass  # цикл уже закрывается

            try:
                async with semaphore:
                    result: ProcessingResult = await asyncio.to_thread(
                        process_video,
                        src,
                        dst,
                        workdir,
                        model_path=settings.model_path,
                        pose_model_path=settings.pose_model_path,
                        with_skeleton=bones,
                        with_gore=gore,
                        progress=progress_cb,
                        cancel=job.cancel_event,
                    )
            except ProcessingCancelled:
                job.active = False
                log.info("Обработка отменена пользователем %s", user_key)
                await _edit_status(status, "❌ <b>Обработка отменена.</b> Временные файлы удалены.")
                return
            except ProcessingError as exc:
                job.active = False
                if "ffmpeg" in str(exc):
                    log.error("Проблема с ffmpeg: %s", exc)
                    await _show_error(message, status, ERROR_NO_FFMPEG)
                else:
                    await _show_error(message, status, f"⚠️ {exc}")
                return

            if job.cancel_event.is_set():
                job.active = False
                await _edit_status(
                    status, "❌ <b>Обработка отменена.</b> Временные файлы удалены."
                )
                return

            job.active = False
            job.uploading = True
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
                duration=max(1, int(round(result.duration))),
                length=OUTPUT_SIZE,
                **kwargs,
            )
            job.uploading = False
            log.info("Кружок отправлен в чат %s (%.1f сек)", message.chat.id, result.duration)

            if status is not None:
                try:
                    await bot.delete_message(chat_id=status.chat.id, message_id=status.message_id)
                except TelegramAPIError:
                    pass
            job.status = None

            total_elapsed = time.monotonic() - job.started_at
            report_text = _render_report(result, total_elapsed)
            report_kwargs: dict = {
                "link_preview_options": LinkPreviewOptions(is_disabled=True),
                "reply_parameters": ReplyParameters(
                    message_id=sent.message_id, allow_sending_without_reply=True
                ),
            }
            if message.message_thread_id is not None:
                report_kwargs["message_thread_id"] = message.message_thread_id
            try:
                await bot.send_message(message.chat.id, report_text, **report_kwargs)
            except TelegramAPIError:
                log.warning("Не удалось отправить отчёт в чат %s", message.chat.id, exc_info=True)

        except Exception:  # noqa: BLE001
            log.exception("Ошибка при обработке видео")
            if job is not None:
                job.active = False
            await _show_error(
                message,
                job.status if job is not None else None,
                "⚠️ Что-то пошло не так при обработке видео. Попробуй отправить его ещё раз.",
            )
        finally:
            if job is not None:
                job.active = False
                job.uploading = False
                jobs.pop(job.id, None)
                active_jobs.pop(user_key, None)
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
