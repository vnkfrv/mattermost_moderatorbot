import asyncio
import json
import os
import logging
import urllib3
import requests

from mattermostdriver.websocket import Websocket
from mattermostdriver import Driver
from dotenv import load_dotenv

from ssl_patch import sslapply
from ai_provider import AIProviderError
from moderation import moderate, format_dm_message
from database import init_db, log_deletion
from link_checker import check_urls
from attachment_checker import check_attachments
from flood_checker import check_flood, reset_user
from redaction import redact

load_dotenv()
sslapply()

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("michael-bot")

driver = Driver(
    {
        "url": os.getenv("URL"),
        "token": os.getenv("BOT_TOKEN"),
        "scheme": "https",
        "port": 443,
        "verify": False,
    }
)

BOT_USERNAME = os.getenv("BOT_USERNAME")
BOT_USER_ID = None  # заполняется после login()

HELP_TEXT = (
    "Бот-модератор Майкл\n\n"
    "Автоматически проверяет каждое сообщение по критериям:\n"
    "• Конфиденциальная информация\n"
    "• Нецензурная лексика\n"
    "• Оскорбления или агрессивное поведение\n"
    "• Спам или флуд\n"
    "• Сообщения не относящиеся к рабочим вопросам\n"
    "• Подозрительные ссылки\n"
    "• Нарушение корпоративных правил\n\n"
)


# ──────────────────────────────────────────────
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# Каждая обёртка над API Mattermost ловит свои ошибки, пишет точный лог
# и НЕ пробрасывает исключение наверх — обработка сообщения не должна падать
# из-за сбоя одного действия (например, не отправился DM).
# ──────────────────────────────────────────────


async def reply(channel_id: str, post_id: str, message: str) -> bool:
    """Ответить в тред на конкретное сообщение."""
    try:
        await asyncio.to_thread(
            driver.posts.create_post,
            options={
                "channel_id": channel_id,
                "message": message,
                "root_id": post_id,
            },
        )
        return True
    except Exception:
        log.exception(
            "Не удалось ответить в тред (channel=%s, post=%s)", channel_id, post_id
        )
        return False


async def react(post_id: str, emoji: str) -> bool:
    """Поставить реакцию на сообщение."""
    try:
        await asyncio.to_thread(
            driver.reactions.create_reaction,
            options={
                "user_id": BOT_USER_ID,
                "post_id": post_id,
                "emoji_name": emoji,
            },
        )
        return True
    except Exception:
        log.exception("Не удалось поставить реакцию на пост %s", post_id)
        return False


async def send_dm(user_id: str, message: str) -> bool:
    """Отправить личное сообщение сотруднику."""
    try:
        dm_channel = await asyncio.to_thread(
            driver.channels.create_direct_message_channel,
            options=[BOT_USER_ID, user_id],
        )
        await asyncio.to_thread(
            driver.posts.create_post,
            options={
                "channel_id": dm_channel["id"],
                "message": message,
            },
        )
        return True
    except Exception:
        log.exception("Не удалось отправить DM пользователю %s", user_id)
        return False


async def delete_post_safe(post_id: str) -> bool:
    """Удалить пост, не роняя обработчик при ошибке."""
    try:
        await asyncio.to_thread(driver.posts.delete_post, post_id)
        log.info("Сообщение %s удалено", post_id)
        return True
    except Exception:
        log.exception("Не удалось удалить сообщение %s", post_id)
        log.warning("Боту нужна роль администратора канала для удаления постов")
        return False


async def log_deletion_safe(*args, **kwargs) -> None:
    """Запись в БД в отдельном потоке, без падения обработчика."""
    try:
        await asyncio.to_thread(log_deletion, *args, **kwargs)
    except Exception:
        log.exception("Не удалось записать удаление в БД")


async def delete_and_notify(
    post_id: str,
    user_id: str,
    username: str,
    first_name: str,
    channel_id: str,
    channel_name: str,
    message: str,
    reason: str,
    scores: list[int] | None,
    content_type: str = "text",
    violation_cat: str | None = None,
):
    """
    Удаляем сообщение, пишем DM нарушителю, пишем в лог БД.
    Каждый шаг изолирован: сбой DM не мешает записи в БД и наоборот.
    """
    # 1. Удаляем сообщение. Если не вышло — не уведомляем (нечего объяснять).
    if not await delete_post_safe(post_id):
        return

    # 2. DM нарушителю (best-effort).
    dm_text = format_dm_message(first_name, message, channel_name, scores, reason)
    if await send_dm(user_id, dm_text):
        log.info("DM отправлен пользователю %s (%s)", first_name, user_id)

    # 3. Запись в БД. Перед записью маскируем секреты, чтобы лог
    #    сам не стал хранилищем конфиденциальных данных.
    await log_deletion_safe(
        user_id,
        username,
        channel_id,
        channel_name,
        redact(message),
        reason,
        content_type,
        violation_cat,
    )


async def get_user_and_channel(user_id: str, channel_id: str) -> tuple[dict, dict]:
    """
    Получаем данные пользователя и канала параллельно.
    При ошибке возвращаем пустые словари — вызывающий код подставит дефолты
    и продолжит работу (модерация важнее, чем красивое имя в DM).
    """
    try:
        user_info, channel_info = await asyncio.gather(
            asyncio.to_thread(driver.users.get_user, user_id),
            asyncio.to_thread(driver.channels.get_channel, channel_id),
        )
        return user_info, channel_info
    except Exception:
        log.exception(
            "Не удалось получить данные пользователя/канала (user=%s, channel=%s)",
            user_id,
            channel_id,
        )
        return {}, {}


# ──────────────────────────────────────────────
# ОСНОВНОЙ ОБРАБОТЧИК
# ──────────────────────────────────────────────


async def handle_message(raw):
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw

        # Обрабатываем новые сообщения и редактирования
        event = data.get("event")
        if event not in ("posted", "post_edited"):
            return

        post = json.loads(data["data"]["post"])

        sender = data["data"].get("sender_name", "")
        message = post.get("message") or ""
        file_ids = post.get("file_ids") or []
        channel_id = post.get("channel_id")
        post_id = post.get("id")
        user_id = post.get("user_id")

        log.info("Сообщение от %s: %s", sender, message)

        # Игнорируем свои сообщения (по ID надёжнее, чем по имени)
        if user_id == BOT_USER_ID or sender in (BOT_USERNAME, f"@{BOT_USERNAME}"):
            return

        # Игнорируем пустые сообщения без вложений
        if not message.strip() and not file_ids:
            return

        # Команда /michael — справка
        if message.strip().lower() in ("/michael", "michael"):
            await reply(channel_id, post_id, HELP_TEXT)
            return

        # Получаем данные пользователя и канала параллельно (с дефолтами при сбое)
        user_info, channel_info = await get_user_and_channel(user_id, channel_id)
        first_name = user_info.get("first_name") or user_info.get(
            "username", "Сотрудник"
        )
        username = user_info.get("username", "")
        channel_name = channel_info.get("display_name") or channel_info.get(
            "name", "канал"
        )

        # content_type для итоговой записи в БД: по умолчанию текст,
        # но если модерируемый текст пришёл из документа — это 'file'.
        moderation_content_type = "text"

        # ── Шаг 0: антифлуд (критерий №4) ───────────────────────────────
        # Считаем только новые сообщения ('posted'), редактирования не копим.
        if event == "posted" and message.strip():
            is_flood, offending_posts = check_flood(
                user_id, message, post_id, channel_id
            )
            if is_flood:
                log.info("Флуд от %s — удаляем повторы и уведомляем", username)

                # 1. Удаляем все сообщения-повторы (в т.ч. текущее).
                for pid, _cid in offending_posts:
                    await delete_post_safe(pid)

                # 2. DM с причиной (без исключения из канала).
                reason = "Спам или флуд (повторяющиеся сообщения)"
                dm_text = format_dm_message(
                    first_name, message, channel_name, None, reason
                )
                await send_dm(user_id, dm_text)

                # 3. Лог в БД (категория 4 — спам/флуд).
                await log_deletion_safe(
                    user_id,
                    username,
                    channel_id,
                    channel_name,
                    redact(message),
                    reason,
                    "text",
                    "4",
                )

                # 4. Чистим историю, чтобы не срабатывать повторно.
                reset_user(user_id)
                return

        # ── Шаг 1: проверка ссылок ──────────────────────────────────────
        if message:
            # check_urls синхронная (внутри блокирующий HTTP) → через to_thread.
            has_bad_links, bad_urls = await asyncio.to_thread(check_urls, message)
            if has_bad_links:
                reason = f"Подозрительные ссылки: {', '.join(bad_urls)}"
                log.info("Удаляем сообщение с подозрительными ссылками от %s", username)
                await delete_and_notify(
                    post_id,
                    user_id,
                    username,
                    first_name,
                    channel_id,
                    channel_name,
                    message,
                    reason,
                    scores=None,
                    content_type="link",
                    violation_cat="6",
                )
                return

        # ── Шаг 2: проверка вложений ────────────────────────────────────
        if file_ids:
            attach_violation, attach_data, content_type = await check_attachments(
                driver, file_ids
            )

            if attach_violation:
                # Опасный тип файла — удаляем сразу
                log.info("Удаляем сообщение с опасным вложением от %s", username)
                await delete_and_notify(
                    post_id,
                    user_id,
                    username,
                    first_name,
                    channel_id,
                    channel_name,
                    message,
                    attach_data,
                    scores=None,
                    content_type=content_type,
                    violation_cat="7",
                )
                return

            # Если из документа извлёкся текст — добавляем к сообщению
            # и помечаем, что источник модерации — файл.
            if attach_data:
                message = f"{message}\n{attach_data}".strip()
                moderation_content_type = "file"

        # ── Шаг 3: модерация текста через AI ────────────────────────────
        full_text = message.strip()
        if not full_text:
            return

        scores, verdict, channel_reply = await asyncio.to_thread(moderate, full_text)
        log.info("Вердикт для '%s': %s %s", full_text[:60], verdict, scores)

        if verdict == "УДАЛИТЬ":
            # Определяем категорию нарушения по максимальному score
            violation_cat = str(scores.index(max(scores)) + 1) if scores else None
            await delete_and_notify(
                post_id,
                user_id,
                username,
                first_name,
                channel_id,
                channel_name,
                full_text,
                channel_reply,
                scores=scores,
                content_type=moderation_content_type,
                violation_cat=violation_cat,
            )

        elif verdict == "УВЕДОМИТЬ":
            await reply(channel_id, post_id, channel_reply)

        elif verdict == "НЕУДАЛИТЬ":
            await react(post_id, "white_check_mark")

    except KeyError as e:
        log.error("Неожиданная структура сообщения, отсутствует ключ: %s", e)
    except json.JSONDecodeError as e:
        log.error("Ошибка парсинга JSON во входящем событии: %s", e)
    except AIProviderError as e:
        # ИИ не настроен / недоступен / вернул мусор. Это ожидаемый класс
        # ошибок — пишем короткое понятное сообщение, без трейсбека.
        log.warning("Сообщение пропущено без модерации (проблема ИИ): %s", e)
    except requests.RequestException as e:
        # Сетевая ошибка при обращении к внешнему сервису (ИИ и т.п.).
        log.error("Сетевая ошибка, сообщение не промодерировано: %s", e)
    except ValueError as e:
        # Чаще всего — не удалось разобрать ответ ИИ. Сообщение НЕ промодерировано.
        log.warning(
            "Сообщение пропущено без модерации (ошибка разбора ответа ИИ): %s", e
        )
    except Exception:
        # Fail-open: при любой неожиданной ошибке сообщение остаётся в чате.
        # Логируем с трейсбеком, чтобы такие случаи были заметны, а не терялись.
        log.exception("Сообщение пропущено без модерации из-за необработанной ошибки")


# ──────────────────────────────────────────────
# ЗАПУСК
# ──────────────────────────────────────────────


async def main():
    global BOT_USER_ID

    # Инициализация БД (внутри своя обработка ошибок — не критично для старта).
    await asyncio.to_thread(init_db)

    # Логин обязателен — без него бот не сможет работать.
    try:
        result = await asyncio.to_thread(driver.login)
        BOT_USER_ID = result.get("id")
    except Exception:
        log.exception("Не удалось залогиниться в Mattermost — бот остановлен")
        return

    log.info("@%s запущен (id=%s)", BOT_USERNAME, BOT_USER_ID)

    # Цикл переподключения WebSocket реализован в ssl_patch.patched_connect:
    # любые обрывы логируются и соединение восстанавливается.
    try:
        driver.websocket = Websocket(driver.options, driver.client.token)
        await driver.websocket.connect(handle_message)
    except Exception:
        log.exception("Критическая ошибка WebSocket — бот остановлен")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log.info("Остановка по Ctrl+C")
    except Exception:
        log.exception("Бот аварийно завершился")
