import os
import time
import sqlite3
import logging
import threading
from datetime import datetime

DB_PATH = os.getenv("DB_PATH", "moderation_log.db")

# Таймаут ожидания разблокировки БД (сек). Под конкурентными записями
# SQLite блокирует файл; с timeout соединение подождёт вместо мгновенной
# ошибки «database is locked».
_DB_TIMEOUT = float(os.getenv("DB_TIMEOUT", "10"))

log = logging.getLogger("michael-bot")


def _connect() -> sqlite3.Connection:
    """Единая точка подключения к БД (с общим таймаутом ожидания блокировки)."""
    return sqlite3.connect(DB_PATH, timeout=_DB_TIMEOUT)


def init_db():
    """Создаём БД и таблицы если не существуют."""
    try:
        with _connect() as conn:
            # WAL — параллельные чтения не блокируют запись и наоборот,
            # что важно под нагрузкой (несколько сообщений в секунду).
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")

            conn.execute("""
                CREATE TABLE IF NOT EXISTS moderation_log (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at       TEXT    NOT NULL,
                    user_id          TEXT    NOT NULL,
                    username         TEXT,
                    channel_id       TEXT    NOT NULL,
                    channel_name     TEXT,
                    content_type     TEXT    DEFAULT 'text',
                    violation_cat    TEXT,
                    message          TEXT    NOT NULL,
                    reason           TEXT    NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_user    ON moderation_log(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_channel ON moderation_log(channel_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_date    ON moderation_log(created_at)")

            conn.execute("""
                CREATE TABLE IF NOT EXISTS blocked_domains (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain     TEXT    NOT NULL UNIQUE,
                    reason     TEXT    DEFAULT 'manual',
                    created_at TEXT    NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_domain ON blocked_domains(domain)")
            conn.commit()
        log.info("БД инициализирована: %s", DB_PATH)
    except Exception:
        # Бот сможет работать и без БД (модерация продолжится), но логирование
        # удалений и чёрный список будут недоступны — поэтому громко предупреждаем.
        log.exception("Не удалось инициализировать БД %s", DB_PATH)


def log_deletion(
    user_id: str,
    username: str,
    channel_id: str,
    channel_name: str,
    message: str,
    reason: str,
    content_type: str = "text",
    violation_cat: str | None = None,
):
    """Записываем удалённое сообщение в лог."""
    created_at = datetime.now().isoformat(timespec="seconds")
    try:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO moderation_log
                    (created_at, user_id, username, channel_id, channel_name,
                     content_type, violation_cat, message, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (created_at, user_id, username, channel_id, channel_name,
                 content_type, violation_cat, message, reason),
            )
            conn.commit()
        log.info("Записано в БД: user=%s message='%s'", username, message[:60])
    except Exception:
        log.exception("Не удалось записать удаление в БД (user=%s)", username)


# ── Чёрный список доменов с кэшем в памяти ─────────────────────────
# get_blocked_domains вызывается на каждое сообщение со ссылкой. Чтобы
# не открывать БД каждый раз под нагрузкой — кэшируем результат на TTL.
_DOMAIN_TTL = float(os.getenv("BLOCKED_DOMAINS_TTL", "60"))
_domains_cache: set[str] | None = None
_domains_ts: float = 0.0
_domains_lock = threading.Lock()


def get_blocked_domains() -> set[str]:
    """Загружаем заблокированные домены (с кэшем на _DOMAIN_TTL секунд)."""
    global _domains_cache, _domains_ts
    now = time.time()

    with _domains_lock:
        if _domains_cache is not None and now - _domains_ts < _DOMAIN_TTL:
            return _domains_cache

    try:
        with _connect() as conn:
            rows = conn.execute("SELECT domain FROM blocked_domains").fetchall()
        result = {row[0] for row in rows}
    except Exception:
        log.exception("Не удалось загрузить чёрный список доменов")
        # Отдаём то, что было в кэше (пусть устаревшее), иначе пустой набор.
        return _domains_cache if _domains_cache is not None else set()

    with _domains_lock:
        _domains_cache = result
        _domains_ts = now
    return result


def add_blocked_domain(domain: str, reason: str = "auto:safe_browsing"):
    """Добавляем домен в чёрный список (если ещё нет) и сбрасываем кэш."""
    global _domains_cache
    created_at = datetime.now().isoformat(timespec="seconds")
    try:
        with _connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO blocked_domains (domain, reason, created_at)
                VALUES (?, ?, ?)
                """,
                (domain, reason, created_at),
            )
            conn.commit()
        # Инвалидируем кэш, чтобы новый домен подхватился при следующей проверке.
        with _domains_lock:
            _domains_cache = None
        log.info("Домен добавлен в чёрный список: %s (%s)", domain, reason)
    except Exception:
        log.exception("Не удалось добавить домен в чёрный список: %s", domain)
