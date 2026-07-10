import io
import os
import logging
import asyncio
from typing import TYPE_CHECKING

import pdfplumber
import docx
import openpyxl
import xlrd
from pptx import Presentation

from ai_provider import AIProviderError
from moderation import moderate_image

if TYPE_CHECKING:
    from mattermostdriver import Driver

log = logging.getLogger("michael-bot")

# Расширения которые блокируем сразу без анализа
BLOCKED_EXTENSIONS = {
    # Исполняемые файлы
    ".exe",
    ".bat",
    ".cmd",
    ".sh",
    ".ps1",
    ".vbs",
    ".js",
    ".jar",
    ".msi",
    ".dll",
    ".scr",
    ".com",
    ".pif",
    # Архивы — подозрительны в корп. чате
    ".zip",
    ".rar",
    ".7z",
    ".tar",
    ".gz",
    ".bz2",
}

# Расширения изображений — отправляем в AI на анализ
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".bmp",
    ".tiff",
}

# Расширения документов — извлекаем текст и проверяем
DOCUMENT_EXTENSIONS = {
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".ppt",
    ".pptx",
    ".txt",
    ".csv",
    ".rtf",
}

# Сигнатуры (магические байты) опасных форматов — чтобы поймать
# исполняемые/архивы, переименованные в безобидное расширение.
# Кортеж: (offset, байты-сигнатура, человекочитаемое описание).
_DANGEROUS_SIGNATURES = [
    (0, b"MZ", "Windows-исполняемый (PE/EXE/DLL)"),
    (0, b"\x7fELF", "ELF-исполняемый"),
    (0, b"PK\x03\x04", "ZIP-архив"),         # см. примечание ниже
    (0, b"Rar!", "RAR-архив"),
    (0, b"7z\xbc\xaf\x27\x1c", "7z-архив"),
    (0, b"\x1f\x8b", "GZIP-архив"),
    (0, b"#!", "shell-скрипт"),
]

# Офисные форматы (docx/xlsx/pptx) тоже начинаются с PK\x03\x04 (это ZIP).
# Поэтому ZIP-сигнатуру считаем опасной только если расширение НЕ офисное.
_OFFICE_ZIP_EXTENSIONS = {".docx", ".xlsx", ".pptx"}


def _get_extension(filename: str) -> str:
    """Возвращает расширение файла в нижнем регистре."""
    return os.path.splitext(filename)[-1].lower()


def _detect_dangerous_signature(file_bytes: bytes, extension: str) -> str | None:
    """
    Проверяет начало файла на сигнатуры исполняемых/архивов.
    Возвращает описание угрозы или None.
    Защищает от переименованных .exe/.zip с безобидным расширением.
    """
    if not file_bytes:
        return None

    for offset, sig, desc in _DANGEROUS_SIGNATURES:
        if file_bytes[offset : offset + len(sig)] == sig:
            # ZIP-сигнатура легитимна для docx/xlsx/pptx — пропускаем.
            if sig == b"PK\x03\x04" and extension in _OFFICE_ZIP_EXTENSIONS:
                continue
            return desc
    return None


async def get_file_info(driver: "Driver", file_id: str) -> dict:
    """Получаем метаданные файла из Mattermost."""
    try:
        info = await asyncio.to_thread(driver.files.get_file_metadata, file_id)
        return info
    except Exception as e:
        log.error("Не удалось получить метаданные файла %s: %s", file_id, e)
        return {}


async def download_file(driver: "Driver", file_id: str) -> bytes | None:
    """
    Скачиваем содержимое файла из Mattermost.

    mattermostdriver для не-JSON ответов возвращает объект requests.Response,
    а не байты, поэтому достаём .content. На всякий случай поддерживаем и
    вариант, когда уже пришли байты.
    """
    try:
        resp = await asyncio.to_thread(driver.files.get_file, file_id)

        if isinstance(resp, (bytes, bytearray)):
            return bytes(resp)
        if hasattr(resp, "content"):
            return resp.content

        log.error(
            "Неожиданный тип ответа при скачивании файла %s: %s",
            file_id,
            type(resp).__name__,
        )
        return None
    except Exception:
        log.exception("Не удалось скачать файл %s", file_id)
        return None


# ── извлечение текста по форматам ───────────────────────────────


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    """Извлекаем текст из PDF через pdfplumber."""
    try:
        text_parts = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            result = "\n".join(text_parts).strip()
            log.info("PDF: извлечено %d символов с %d страниц", len(result), page_count)
        return result
    except Exception as e:
        log.error("Ошибка извлечения текста из PDF: %s", e)
        return ""


def _extract_text_from_docx(file_bytes: bytes) -> str:
    """Извлекаем текст из DOCX через python-docx (параграфы + таблицы)."""
    try:
        doc = docx.Document(io.BytesIO(file_bytes))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        parts.append(cell.text.strip())
        result = "\n".join(parts).strip()
        log.info("DOCX: извлечено %d символов", len(result))
        return result
    except Exception as e:
        log.error("Ошибка извлечения текста из DOCX: %s", e)
        return ""


def _extract_text_from_xlsx(file_bytes: bytes) -> str:
    """Извлекаем текст из XLSX через openpyxl (все листы, все непустые ячейки)."""
    try:
        wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
        parts = []
        for ws in wb.worksheets:
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) for c in row if c is not None and str(c).strip()]
                if cells:
                    parts.append("\t".join(cells))
        wb.close()
        result = "\n".join(parts).strip()
        log.info("XLSX: извлечено %d символов", len(result))
        return result
    except Exception as e:
        log.error("Ошибка извлечения текста из XLSX: %s", e)
        return ""


def _extract_text_from_xls(file_bytes: bytes) -> str:
    """Извлекаем текст из устаревшего XLS через xlrd."""
    try:
        book = xlrd.open_workbook(file_contents=file_bytes)
        parts = []
        for sheet in book.sheets():
            for r in range(sheet.nrows):
                cells = [
                    str(sheet.cell_value(r, c))
                    for c in range(sheet.ncols)
                    if str(sheet.cell_value(r, c)).strip()
                ]
                if cells:
                    parts.append("\t".join(cells))
        result = "\n".join(parts).strip()
        log.info("XLS: извлечено %d символов", len(result))
        return result
    except Exception as e:
        log.error("Ошибка извлечения текста из XLS: %s", e)
        return ""


def _extract_text_from_pptx(file_bytes: bytes) -> str:
    """Извлекаем текст из PPTX через python-pptx (все слайды, все текстовые фигуры)."""
    try:
        prs = Presentation(io.BytesIO(file_bytes))
        parts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame and shape.text_frame.text.strip():
                    parts.append(shape.text_frame.text.strip())
        result = "\n".join(parts).strip()
        log.info("PPTX: извлечено %d символов", len(result))
        return result
    except Exception as e:
        log.error("Ошибка извлечения текста из PPTX: %s", e)
        return ""


def _extract_text_from_document(file_bytes: bytes, extension: str) -> str:
    """
    Извлекаем текст из документа в зависимости от расширения.
    Поддерживаемые форматы: .pdf, .docx, .xlsx, .xls, .pptx, .txt, .csv, .rtf

    Устаревшие бинарные .doc и .ppt здесь не парсятся (нужна конвертация
    через LibreOffice) — для них вернётся пустая строка, см. примечание
    в check_attachments, где это решается на уровне политики.
    """
    if extension == ".pdf":
        return _extract_text_from_pdf(file_bytes)
    if extension == ".docx":
        return _extract_text_from_docx(file_bytes)
    if extension == ".xlsx":
        return _extract_text_from_xlsx(file_bytes)
    if extension == ".xls":
        return _extract_text_from_xls(file_bytes)
    if extension == ".pptx":
        return _extract_text_from_pptx(file_bytes)
    if extension in (".txt", ".csv", ".rtf"):
        try:
            return file_bytes.decode("utf-8", errors="ignore").strip()
        except Exception as e:
            log.error("Ошибка чтения текстового файла: %s", e)
            return ""

    # .doc, .ppt — устаревшие бинарные форматы, без конвертации не парсятся.
    log.warning("Извлечение текста из %s не поддерживается напрямую", extension)
    return ""


def _analyze_image(file_bytes: bytes, mime_type: str, filename: str) -> tuple[bool, str]:
    """
    Анализ изображения через vision-модель.
    Возвращает (нарушение, причина).

    Fail-open: при любой ошибке (vision не поддерживается, сеть, неразборчивый
    ответ) считаем изображение допустимым и НЕ удаляем — чтобы бот не сносил
    картинки из-за собственных сбоев.
    """
    log.info("Анализ изображения: %s (%d байт, mime=%s)", filename, len(file_bytes), mime_type)
    try:
        should_delete, reasons, _cat = moderate_image(file_bytes, mime_type)
        reason = ", ".join(reasons)
        if should_delete:
            log.info("Изображение %s нарушает правила: %s", filename, reason)
        return should_delete, reason
    except AIProviderError as e:
        log.warning("Vision недоступен для %s (%s) — изображение пропущено", filename, e)
        return False, ""
    except ValueError as e:
        log.warning("Не удалось разобрать вердикт по изображению %s: %s", filename, e)
        return False, ""
    except Exception:
        log.exception("Ошибка анализа изображения %s — пропускаем", filename)
        return False, ""


async def check_attachments(
    driver: "Driver",
    file_ids: list[str],
) -> tuple[bool, str, str]:
    """
    Главная функция проверки вложений.

    Проверяет ВСЕ вложения сообщения:
    - опасный тип файла (по расширению ИЛИ по магическим байтам) → блок сразу;
    - изображения → отправляются в AI;
    - документы → из всех собирается текст и склеивается в один блок.

    Возвращает:
        is_violation  — найдено нарушение (опасный файл / плохое изображение)
        reason/text   — причина нарушения ИЛИ извлечённый из документов текст
        content_type  — 'image' | 'file' | 'text' (для БД)
    """
    if not file_ids:
        return False, "", "text"

    extracted_texts: list[str] = []

    for file_id in file_ids:
        try:
            info = await get_file_info(driver, file_id)
            if not info:
                continue

            filename = info.get("name", "")
            extension = _get_extension(filename)
            mime_type = info.get("mime_type", "")
            size = info.get("size", 0)

            log.info(
                "Проверка вложения: %s (ext=%s, mime=%s, size=%d)",
                filename,
                extension,
                mime_type,
                size,
            )

            # 1. Блокируем опасные типы по расширению — без скачивания.
            if extension in BLOCKED_EXTENSIONS:
                log.info("Заблокировано вложение по расширению: %s", filename)
                return True, f"Подозрительный тип файла: {filename}", "file"

            # 2. Изображения — отправляем в AI.
            if extension in IMAGE_EXTENSIONS or mime_type.startswith("image/"):
                file_bytes = await download_file(driver, file_id)
                if file_bytes:
                    # Защита от переименованного исполняемого под видом картинки.
                    danger = _detect_dangerous_signature(file_bytes, extension)
                    if danger:
                        log.info("Файл %s выдаёт себя за изображение, но это %s", filename, danger)
                        return True, f"Подозрительный файл (на самом деле {danger}): {filename}", "file"

                    # Vision-запрос блокирующий → уводим в отдельный поток.
                    is_bad, reason = await asyncio.to_thread(
                        _analyze_image, file_bytes, mime_type, filename
                    )
                    if is_bad:
                        return True, reason, "image"
                continue

            # 3. Документы — извлекаем текст для последующей модерации.
            if extension in DOCUMENT_EXTENSIONS:
                file_bytes = await download_file(driver, file_id)
                if not file_bytes:
                    continue

                # Документ может быть переименованным .exe/.zip.
                danger = _detect_dangerous_signature(file_bytes, extension)
                if danger:
                    log.info("Документ %s на самом деле %s — блокируем", filename, danger)
                    return True, f"Подозрительный файл (на самом деле {danger}): {filename}", "file"

                text = _extract_text_from_document(file_bytes, extension)
                if text:
                    log.info("Из %s извлечено %d символов текста", filename, len(text))
                    extracted_texts.append(text)
                else:
                    log.info("Из %s текст не извлечён", filename)
                continue

            # 4. Неизвестное расширение — скачиваем и проверяем хотя бы сигнатуру.
            file_bytes = await download_file(driver, file_id)
            if file_bytes:
                danger = _detect_dangerous_signature(file_bytes, extension)
                if danger:
                    log.info("Файл %s неизвестного типа, но это %s — блокируем", filename, danger)
                    return True, f"Подозрительный файл (на самом деле {danger}): {filename}", "file"

        except Exception:
            # Изолируем сбой одного вложения, чтобы проверить остальные.
            log.exception("Ошибка при проверке вложения %s — пропускаем", file_id)
            continue

    # Собираем текст всех документов в один блок для модерации.
    if extracted_texts:
        combined = "\n".join(extracted_texts).strip()
        return False, combined, "file"

    return False, "", "file"