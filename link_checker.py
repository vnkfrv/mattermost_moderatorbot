import re
import os
import logging
import requests
from urllib.parse import urlparse

from database import get_blocked_domains, add_blocked_domain

log = logging.getLogger("michael-bot")

# Распространённые TLD для распознавания «голых» доменов без http/www
# (example.com/malware). Список можно расширять.
_BARE_TLDS = (
    r"ru|com|net|org|io|info|biz|me|co|app|dev|xyz|top|online|site|"
    r"shop|club|pro|tech|cc|tv|su|рф"
)

# Regex для извлечения ссылок из текста:
#  1) полные ссылки со схемой http(s)://
#  2) ссылки, начинающиеся с www.
#  3) «голые» домены вида example.com/path с известным TLD
#     (с отсечкой email — отрицательный lookbehind на '@' и word-символ/точку)
URL_RE = re.compile(
    r"https?://[^\s\]\[\"'<>]+"
    r"|www\.[^\s\]\[\"'<>]+"
    r"|(?<![@\w.])(?:[a-zA-Z0-9-]+\.)+(?:" + _BARE_TLDS + r")(?:/[^\s\]\[\"'<>]*)?(?![@\w])",
    re.IGNORECASE,
)

SAFE_BROWSING_URL = "https://safebrowsing.googleapis.com/v4/threatMatches:find"


def extract_urls(text: str) -> list[str]:
    """Извлекаем все ссылки из текста (без дубликатов, с сохранением порядка)."""
    seen = set()
    result = []
    for url in URL_RE.findall(text):
        if url not in seen:
            seen.add(url)
            result.append(url)
    return result


def _normalize_domain(url: str) -> str:
    """Извлекаем домен без www."""
    if not url.startswith("http"):
        url = "http://" + url
    return urlparse(url).netloc.lower().removeprefix("www.")


def _check_blacklist(urls: list[str]) -> list[str]:
    """Проверяем домены по локальному списку из БД."""
    blocked = get_blocked_domains()
    bad = [u for u in urls if _normalize_domain(u) in blocked]
    if bad:
        log.info("Найдены домены из чёрного списка: %s", bad)
    return bad


def _check_safe_browsing(urls: list[str]) -> list[str]:
    """
    Проверяем через Google Safe Browsing API.
    Найденные опасные домены автоматически добавляем в БД.
    """
    api_key = os.getenv("SAFE_BROWSING_KEY")
    if not api_key:
        log.warning("SAFE_BROWSING_KEY не задан, проверка Safe Browsing пропущена")
        return []

    payload = {
        "client": {"clientId": "michael-bot", "clientVersion": "1.0"},
        "threatInfo": {
            "threatTypes": [
                "MALWARE",
                "SOCIAL_ENGINEERING",  # фишинг
                "UNWANTED_SOFTWARE",
                "POTENTIALLY_HARMFUL_APPLICATION",
            ],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": u} for u in urls],
        },
    }

    try:
        resp = requests.post(
            SAFE_BROWSING_URL,
            params={"key": api_key},
            json=payload,
            timeout=5,
        )
        resp.raise_for_status()
        matches = resp.json().get("matches", [])
        bad_urls = [m["threat"]["url"] for m in matches]

        # Автоматически добавляем найденные домены в БД
        for url in bad_urls:
            domain = _normalize_domain(url)
            add_blocked_domain(domain, reason="auto:safe_browsing")

        if bad_urls:
            log.info("Safe Browsing обнаружил опасные URL: %s", bad_urls)

        return bad_urls

    except requests.Timeout:
        log.error("Safe Browsing API: timeout")
        return []
    except Exception as e:
        log.error("Safe Browsing API ошибка: %s", e)
        return []


def check_urls(text: str) -> tuple[bool, list[str]]:
    """
    Главная функция проверки ссылок (синхронная — вызывать через
    asyncio.to_thread, т.к. внутри блокирующий HTTP-запрос).

    Возвращает (есть_нарушение, список_плохих_url).
    При любой внутренней ошибке логирует её и возвращает (False, []),
    чтобы не ронять обработку сообщения.

    Порядок:
    1. Извлекаем все ссылки из текста
    2. Проверяем по локальному чёрному списку в БД (быстро, без API)
    3. Оставшиеся — отправляем в Safe Browsing (API)
    4. Новые опасные домены автоматически попадают в БД
    """
    try:
        urls = extract_urls(text)
        if not urls:
            return False, []

        log.info("Найдено ссылок: %d → %s", len(urls), urls)

        # Шаг 1: локальный чёрный список
        bad = _check_blacklist(urls)

        # Шаг 2: Safe Browsing только для тех, что не в локальном списке
        unchecked = [u for u in urls if u not in bad]
        if unchecked:
            safe_browsing_bad = _check_safe_browsing(unchecked)
            bad += [u for u in safe_browsing_bad if u not in bad]

        return bool(bad), bad
    except Exception:
        log.exception("Ошибка проверки ссылок — пропускаем")
        return False, []