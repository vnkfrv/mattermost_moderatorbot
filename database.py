import sqlite3
import logging
from datetime import datetime

DB_PATH = "moderation_log.db"

log = logging.getLogger("michael-bot")


def init_db():
    """Создаём БД и таблицы если не существуют."""
    try:
        with sqlite3.connect(DB_PATH) as conn:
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
        with sqlite3.connect(DB_PATH) as conn:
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


def get_blocked_domains() -> set[str]:
    """Загружаем все заблокированные домены из БД."""
    try:
        with sqlite3.connect(DB_PATH) as conn:
            rows = conn.execute("SELECT domain FROM blocked_domains").fetchall()
        return {row[0] for row in rows}
    except Exception:
        log.exception("Не удалось загрузить чёрный список доменов")
        return set()


def add_blocked_domain(domain: str, reason: str = "auto:safe_browsing"):
    """Добавляем домен в чёрный список (если ещё нет)."""
    created_at = datetime.now().isoformat(timespec="seconds")
    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO blocked_domains (domain, reason, created_at)
                VALUES (?, ?, ?)
                """,
                (domain, reason, created_at),
            )
            conn.commit()
        log.info("Домен добавлен в чёрный список: %s (%s)", domain, reason)
    except Exception:
        log.exception("Не удалось добавить домен в чёрный список: %s", domain)