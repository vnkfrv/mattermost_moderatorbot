import asyncio
import json
import os
import time
import logging
import urllib3
import requests
from concurrent.futures import ThreadPoolExecutor

from mattermostdriver.websocket import Websocket
from mattermostdriver import Driver
from dotenv import load_dotenv

from ssl_patch import sslapply
from ai_provider import AIProviderError
from moderation import (
    moderate,
    format_dm_message,
    format_dm_feedback,
    bot_info,
    dm_info,
)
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

# ── Настройки под нагрузку ──────────────────────────────────────────
# Сколько сообщений обрабатывать одновременно. Каждое обращение к ИИ —
# это блокирующий HTTP в отдельном потоке; параллелизм не даёт медленному
# запросу застопорить очередь входящих сообщений.
MAX_CONCURRENT_MESSAGES = int(os.getenv("MAX_CONCURRENT_MESSAGES", "20"))

# Верхний предел задач «в полёте». Защита от неконтролируемого роста памяти,
# если поток входящих устойчиво превышает пропускную способность.
MAX_QUEUED_MESSAGES = int(os.getenv("MAX_QUEUED_MESSAGES", "500"))

# Размер пула потоков для asyncio.to_thread (HTTP к Mattermost/ИИ, работа с БД).
THREAD_WORKERS = int(os.getenv("THREAD_WORKERS", "40"))

# TTL кэша данных пользователей/каналов (сек): имена меняются редко, а запрос
# на каждое сообщение — лишняя нагрузка на API Mattermost.
META_CACHE_TTL = float(os.getenv("META_CACHE_TTL", "300"))

_semaphore: asyncio.Semaphore | None = None  # создаётся в main() под циклом
_inflight: set[asyncio.Task] = set()

# Кэши метаданных: id -> (timestamp, data).
_user_cache: dict[str, tuple[float, dict]] = {}
_channel_cache: dict[str, tuple[float, dict]] = {}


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
    reasons: list[str],
    content_type: str = "text",
    violation_cat: str | None = None,
):
    """
    Удаляем сообщение, пишем DM нарушителю, пишем в лог БД.
    Каждый шаг изолирован: сбой DM не мешает записи в БД и наоборот.
    reasons — список нарушенных категорий (в сообщении может быть несколько).
    """
    # 1. Удаляем сообщение. Если не вышло — не уведомляем (нечего объяснять).
    if not await delete_post_safe(post_id):
        return

    # 2. DM нарушителю (best-effort).
    dm_text = format_dm_message(first_name, channel_name, reasons)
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
        "; ".join(reasons),
        content_type,
        violation_cat,
    )


async def _cached_fetch(cache: dict, key: str, fetch) -> dict:
    """
    Возвращает данные из кэша или тянет через API (в отдельном потоке) и кладёт
    в кэш на META_CACHE_TTL. При ошибке отдаёт {} и НЕ кэширует (чтобы повторить).
    """
    now = time.time()
    hit = cache.get(key)
    if hit and now - hit[0] < META_CACHE_TTL:
        return hit[1]
    try:
        data = await asyncio.to_thread(fetch, key)
    except Exception:
        log.exception("Не удалось получить метаданные (key=%s)", key)
        return {}
    if data:
        # Простая защита от разрастания кэша: при переполнении сбрасываем.
        if len(cache) > 10000:
            cache.clear()
        cache[key] = (now, data)
    return data or {}


async def get_user_and_channel(user_id: str, channel_id: str) -> tuple[dict, dict]:
    """
    Получаем данные пользователя и канала параллельно (с кэшем и дефолтами).
    Модерация важнее красивого имени в DM, поэтому при сбое возвращаем {}.
    """
    return await asyncio.gather(
        _cached_fetch(_user_cache, user_id, driver.users.get_user),
        _cached_fetch(_channel_cache, channel_id, driver.channels.get_channel),
    )


async def evaluate_message(message: str, file_ids: list[str]) -> tuple[list[str], str | None]:
    """
    Собирает ВСЕ нарушения сообщения (для обратной связи в ЛС): ссылки,
    вложения/изображения и текст через ИИ. Ничего не удаляет.
    Возвращает (reasons, violation_cat).
    """
    reasons: list[str] = []
    cats: list[str] = []
    text = message or ""

    # Ссылки.
    if text.strip():
        has_bad, bad_urls = await asyncio.to_thread(check_urls, text)
        if has_bad:
            reasons.append(f"Подозрительные ссылки: {', '.join(bad_urls)}")
            cats.append("6")

    # Вложения: опасный файл/плохая картинка — нарушение; из документов берём текст.
    if file_ids:
        attach_violation, attach_data, _ctype = await check_attachments(driver, file_ids)
        if attach_violation:
            reasons.append(attach_data)
            cats.append("7")
        elif attach_data:
            text = f"{text}\n{attach_data}".strip()

    # Текст через ИИ.
    if text.strip():
        should_delete, ai_reasons, ai_cat = await asyncio.to_thread(moderate, text)
        if should_delete:
            for r in ai_reasons:
                if r not in reasons:
                    reasons.append(r)
            if ai_cat:
                cats.append(ai_cat)

    return reasons, (",".join(cats) if cats else None)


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

        log.info("Сообщение от %s: %s", sender, message[:120])

        # Игнорируем свои сообщения (по ID надёжнее, чем по имени)
        if user_id == BOT_USER_ID or sender in (BOT_USERNAME, f"@{BOT_USERNAME}"):
            return

        # Игнорируем пустые сообщения без вложений
        if not message.strip() and not file_ids:
            return

        # Получаем данные пользователя и канала параллельно (с дефолтами при сбое).
        # Тип канала нужен, чтобы отличить личку (D) от обычного канала.
        user_info, channel_info = await get_user_and_channel(user_id, channel_id)
        first_name = user_info.get("first_name") or user_info.get(
            "username", "Сотрудник"
        )
        username = user_info.get("username", "")
        channel_name = channel_info.get("display_name") or channel_info.get(
            "name", "канал"
        )
        is_dm = channel_info.get("type") == "D"

        # ── Бота позвали: /michael или @упоминание → инфо о боте ────────
        text_low = message.strip().lower()
        mentioned = bool(BOT_USERNAME) and f"@{BOT_USERNAME}".lower() in text_low
        if text_low in ("/michael", "michael") or mentioned:
            await reply(channel_id, post_id, dm_info() if is_dm else bot_info())
            return

        # ── Личные сообщения: НЕ удаляем (нет прав), а даём вердикт ──────
        if is_dm:
            reasons, _cat = await evaluate_message(message, file_ids)
            log.info(
                "ЛС от %s: %s",
                username,
                f"нарушения: {', '.join(reasons)}" if reasons else "без нарушений",
            )
            await reply(channel_id, post_id, format_dm_feedback(reasons))
            return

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
                reasons = ["Спам или флуд (повторяющиеся сообщения)"]

                # 1. Удаляем все сообщения-повторы (в т.ч. текущее).
                for pid, _cid in offending_posts:
                    await delete_post_safe(pid)

                # 2. DM с причиной (без исключения из канала).
                await send_dm(
                    user_id, format_dm_message(first_name, channel_name, reasons)
                )

                # 3. Лог в БД (категория 4 — спам/флуд).
                await log_deletion_safe(
                    user_id,
                    username,
                    channel_id,
                    channel_name,
                    redact(message),
                    "; ".join(reasons),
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
                reasons = [f"Подозрительные ссылки: {', '.join(bad_urls)}"]
                log.info("Удаляем сообщение с подозрительными ссылками от %s", username)
                await delete_and_notify(
                    post_id,
                    user_id,
                    username,
                    first_name,
                    channel_id,
                    channel_name,
                    message,
                    reasons,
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
                # Опасный тип файла / плохая картинка — удаляем сразу.
                log.info("Удаляем сообщение с опасным вложением от %s", username)
                await delete_and_notify(
                    post_id,
                    user_id,
                    username,
                    first_name,
                    channel_id,
                    channel_name,
                    message,
                    [attach_data],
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

        should_delete, reasons, violation_cat = await asyncio.to_thread(
            moderate, full_text
        )
        log.info(
            "Вердикт для '%s': %s",
            full_text[:60],
            f"УДАЛИТЬ ({', '.join(reasons)})" if should_delete else "оставить",
        )

        # Всего два исхода: удаляем (с уведомлением) либо ничего не делаем.
        if should_delete:
            await delete_and_notify(
                post_id,
                user_id,
                username,
                first_name,
                channel_id,
                channel_name,
                full_text,
                reasons,
                content_type=moderation_content_type,
                violation_cat=violation_cat,
            )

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
# ДИСПЕТЧЕР (параллельная обработка под нагрузкой)
# ──────────────────────────────────────────────


async def _guarded_handle(raw) -> None:
    """Обработка одного сообщения под семафором (ограничение параллелизма)."""
    async with _semaphore:
        await handle_message(raw)


async def dispatch(raw) -> None:
    """
    Точка входа для WebSocket. НЕ блокирует цикл чтения: каждое сообщение
    уходит в отдельную задачу, поэтому медленный запрос к ИИ не задерживает
    остальные. Семафор ограничивает одновременную обработку, а жёсткий предел
    очереди защищает память при устойчивой перегрузке.
    """
    if len(_inflight) >= MAX_QUEUED_MESSAGES:
        log.warning(
            "Перегрузка: %d задач в обработке — сообщение пропущено без модерации",
            len(_inflight),
        )
        return
    task = asyncio.create_task(_guarded_handle(raw))
    _inflight.add(task)
    task.add_done_callback(_inflight.discard)


# ──────────────────────────────────────────────
# ЗАПУСК
# ──────────────────────────────────────────────


async def main():
    global BOT_USER_ID, _semaphore

    # Пул потоков для блокирующих вызовов (HTTP к Mattermost/ИИ, SQLite).
    # Дефолтный executor слишком мал (~cpu+4) для десятков параллельных запросов.
    loop = asyncio.get_running_loop()
    loop.set_default_executor(
        ThreadPoolExecutor(max_workers=THREAD_WORKERS, thread_name_prefix="mmbot")
    )
    _semaphore = asyncio.Semaphore(MAX_CONCURRENT_MESSAGES)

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
        await driver.websocket.connect(dispatch)
    except Exception:
        log.exception("Критическая ошибка WebSocket — бот остановлен")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log.info("Остановка по Ctrl+C")
    except Exception:
        log.exception("Бот аварийно завершился")
