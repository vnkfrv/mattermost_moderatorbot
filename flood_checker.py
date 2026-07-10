"""
Детекция спама и флуда (критерий №4) — то, что нельзя определить
по одному сообщению, потому что нейросеть видит только текущий текст.

Идея: храним в памяти недавние сообщения каждого пользователя
(скользящее окно по времени). Если за окно набирается N похожих
сообщений — это флуд, пользователя нужно исключить из канала.

«Похожих» — не обязательно дословно: сравнение нечёткое
(difflib.SequenceMatcher), поэтому «привет», «привет!», «привееет»
считаются одним и тем же.

Состояние — в оперативной памяти процесса. При перезапуске бота
история обнуляется (для антифлуда это нормально). Если в будущем бот
будет масштабироваться на несколько процессов, это место нужно
вынести в общий стор (Redis и т.п.).
"""

import os
import re
import time
import logging
from collections import deque, defaultdict
from difflib import SequenceMatcher

log = logging.getLogger("michael-bot")

# ── настройки (можно переопределить через окружение) ────────────
# Окно наблюдения в секундах. Считаем флудом серию похожих сообщений
# в пределах этого окна (по сути «пишет одно и то же каждые 1–60 сек»).
FLOOD_WINDOW_SEC = int(os.getenv("FLOOD_WINDOW_SEC", "60"))

# Сколько похожих сообщений (включая текущее) за окно → флуд.
FLOOD_THRESHOLD = int(os.getenv("FLOOD_THRESHOLD", "3"))

# Порог похожести 0..1 (1 = дословно). 0.85 ловит мелкие отличия.
FLOOD_SIMILARITY = float(os.getenv("FLOOD_SIMILARITY", "0.85"))

# Сколько сообщений на пользователя держим максимум (защита памяти).
_MAX_PER_USER = 50

# user_id -> deque[(timestamp, normalized_text, post_id, channel_id)]
_history: dict[str, deque] = defaultdict(lambda: deque(maxlen=_MAX_PER_USER))

# Периодическая чистка «протухших» пользователей, чтобы словарь не рос
# бесконечно за время долгой работы (один раз в _SWEEP_INTERVAL сек).
_SWEEP_INTERVAL = 300
_last_sweep = 0.0


def _sweep(now: float) -> None:
    """Удаляет пользователей, у которых вся история вышла за окно наблюдения."""
    global _last_sweep
    if now - _last_sweep < _SWEEP_INTERVAL:
        return
    _last_sweep = now
    stale = [
        uid for uid, dq in _history.items()
        if not dq or now - dq[-1][0] > FLOOD_WINDOW_SEC
    ]
    for uid in stale:
        _history.pop(uid, None)


def _normalize(text: str) -> str:
    """Приводим текст к виду, устойчивому к мелким различиям."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)  # схлопываем пробелы
    return text


def _similar(a: str, b: str) -> float:
    """Коэффициент похожести двух строк 0..1."""
    return SequenceMatcher(None, a, b).ratio()


def check_flood(
    user_id: str,
    message: str,
    post_id: str,
    channel_id: str,
) -> tuple[bool, list[tuple[str, str]]]:
    """
    Регистрирует сообщение и проверяет на флуд.

    Возвращает:
        is_flood        — обнаружен флуд (порог превышен)
        offending_posts — список (post_id, channel_id) сообщений-повторов,
                          которые стоит удалить (включая текущее).
                          Пусто, если флуда нет.
    """
    now = time.time()
    norm = _normalize(message)
    if not norm:
        return False, []

    _sweep(now)
    dq = _history[user_id]

    # Чистим всё, что вышло за окно наблюдения.
    while dq and now - dq[0][0] > FLOOD_WINDOW_SEC:
        dq.popleft()

    # Ищем похожие сообщения в пределах окна.
    similar = [entry for entry in dq if _similar(entry[1], norm) >= FLOOD_SIMILARITY]

    # Регистрируем текущее сообщение.
    dq.append((now, norm, post_id, channel_id))

    # Текущее + найденные похожие.
    if len(similar) + 1 >= FLOOD_THRESHOLD:
        offending = similar + [(now, norm, post_id, channel_id)]
        # (post_id, channel_id) без дубликатов, сохраняя порядок.
        seen = set()
        posts: list[tuple[str, str]] = []
        for entry in offending:
            pid, cid = entry[2], entry[3]
            if pid and (pid, cid) not in seen:
                seen.add((pid, cid))
                posts.append((pid, cid))

        # Сбрасываем историю пользователя, чтобы не срабатывать повторно
        # на тех же сообщениях.
        dq.clear()

        log.info(
            "Флуд от %s: %d похожих сообщений за %d сек",
            user_id,
            len(offending),
            FLOOD_WINDOW_SEC,
        )
        return True, posts

    return False, []


def reset_user(user_id: str) -> None:
    """Очистить историю пользователя (например, после исключения)."""
    _history.pop(user_id, None)