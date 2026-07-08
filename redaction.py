"""
Редакция (маскирование) секретных данных в тексте.

Назначение: перед тем как сохранить удалённое сообщение в лог-БД,
мы маскируем структурированные секреты (карты, телефоны, email, СНИЛС,
паспорта, длинные числовые идентификаторы), чтобы лог модерации сам
не стал хранилищем персональных данных.

Важно: это эвристический слой на регулярках. Он надёжно ловит данные
с понятной структурой, но НЕ заменяет семантическую проверку ИИ
(например, «наша выручка за квартал — 50 млн» регуляркой не поймать).
Когда корпоративный ИИ начнёт возвращать спаны найденных секретов,
их можно передать в redact() через параметр spans — см. ниже.
"""

import re

# Маскирующий символ
_MASK_CHAR = "*"


def _mask_alnum(text: str) -> str:
    """Заменяет все буквы/цифры на звёздочки, сохраняя разделители (пробелы, дефисы)."""
    return re.sub(r"[0-9A-Za-zА-Яа-яЁё]", _MASK_CHAR, text)


def _mask_keep_tail(text: str, keep: int = 4) -> str:
    """Маскирует всё, кроме последних `keep` цифр (удобно для карт/телефонов в аудите)."""
    digits = [c for c in text if c.isdigit()]
    if len(digits) <= keep:
        return _mask_alnum(text)

    cutoff = len(digits) - keep
    seen = 0
    out = []
    for c in text:
        if c.isdigit():
            seen += 1
            out.append(c if seen > cutoff else _MASK_CHAR)
        elif c.isalpha():
            out.append(_MASK_CHAR)
        else:
            out.append(c)
    return "".join(out)


# Порядок важен: сначала специфичные шаблоны (с контекстом/префиксом),
# потом «жадные» числовые последовательности.
# Каждый элемент: (имя, скомпилированная_регулярка, функция_маскирования)
_RULES = [
    # email — маскируем целиком
    (
        "email",
        re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
        lambda m: _mask_alnum(m.group(0)),
    ),
    # Телефон РФ: +7/8, далее 10 цифр с любыми разделителями
    (
        "phone",
        re.compile(
            r"(?<!\d)(?:\+7|8)[\s\-(]*\d{3}[\s\-)]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)"
        ),
        lambda m: _mask_keep_tail(m.group(0), keep=4),
    ),
    # Банковская карта: 13–19 цифр группами по 4 (с пробелами/дефисами)
    (
        "card",
        re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?<![ -])(?!\d)"),
        lambda m: _mask_keep_tail(m.group(0), keep=4),
    ),
    # СНИЛС: 123-456-789 01
    (
        "snils",
        re.compile(r"(?<!\d)\d{3}-\d{3}-\d{3}\s?\d{2}(?!\d)"),
        lambda m: _mask_alnum(m.group(0)),
    ),
    # Паспорт РФ: 12 34 567890
    (
        "passport",
        re.compile(r"(?<!\d)\d{2}\s?\d{2}\s?\d{6}(?!\d)"),
        lambda m: _mask_alnum(m.group(0)),
    ),
    # Длинные числовые идентификаторы (ИНН, счета и пр.): 10+ цифр подряд
    (
        "long_number",
        re.compile(r"(?<!\d)\d{10,}(?!\d)"),
        lambda m: _mask_keep_tail(m.group(0), keep=2),
    ),
]


def redact(text: str, spans: list[tuple[int, int]] | None = None) -> str:
    """
    Возвращает текст с замаскированными секретами.

    text  — исходное сообщение.
    spans — опциональный список (start, end) диапазонов, которые нужно
            замаскировать дополнительно. Сюда в будущем можно передавать
            позиции секретов, найденные корпоративным ИИ (семантически),
            не меняя остальную логику.
    """
    if not text:
        return text

    result = text

    # 1. Регулярочные шаблоны. После маскирования цифры превращаются в '*',
    #    поэтому более «жадные» числовые правила уже не зацепят то,
    #    что замаскировали специфичные правила выше.
    for _name, pattern, masker in _RULES:
        result = pattern.sub(masker, result)

    # 2. Спаны от ИИ (если переданы). Маскируем по исходным координатам.
    if spans:
        # Идём с конца, чтобы индексы не «съезжали».
        chars = list(result)
        for start, end in sorted(spans, reverse=True):
            if 0 <= start < end <= len(chars):
                for i in range(start, end):
                    if chars[i].isalnum():
                        chars[i] = _MASK_CHAR
        result = "".join(chars)

    return result