"""
Слой провайдеров ИИ.

Здесь и ТОЛЬКО здесь живёт всё, что специфично для конкретной нейросети
(GigaChat или MagnitGPT): аутентификация, эндпоинты, формат запроса.

Остальной код (moderation.py) общается с ИИ через единый интерфейс
AIProvider.analyze(...) и про устройство конкретного API ничего не знает.

Чтобы перевести бота на другую нейросеть:
1. Добавить новый класс-наследник AIProvider.
2. Зарегистрировать его в create_provider().
"""

import os
import time
import base64
import logging
import threading
from abc import ABC, abstractmethod

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

log = logging.getLogger("michael-bot")

# Таймауты сетевых вызовов (сек)
_AUTH_TIMEOUT = 10      # для GigaChat (если он ещё используется)
_CHAT_TIMEOUT = int(os.getenv("AI_TIMEOUT", "30"))

# Сколько раз повторить запрос при временной сетевой ошибке (таймаут,
# обрыв соединения, 5xx). Между попытками — небольшая пауза.
_MAX_RETRIES = int(os.getenv("AI_MAX_RETRIES", "2"))
_RETRY_BACKOFF = float(os.getenv("AI_RETRY_BACKOFF", "1.5"))


class AIProviderError(RuntimeError):
    """
    Ошибка на стороне провайдера ИИ (не настроен, недоступен, вернул мусор).

    Вводится, чтобы вызывающий код (moderation/bot) мог отличать проблемы
    именно ИИ от прочих ошибок и не ронять обработку сообщения.
    """


class AIProvider(ABC):
    """Единый интерфейс к нейросети-модератору."""

    @abstractmethod
    def analyze(self, system_prompt: str, user_text: str) -> str:
        """
        Отправляет system_prompt + user_text в модель и возвращает
        СЫРОЙ текстовый ответ. Разбор ответа — задача вызывающего кода.
        """
        ...

    def analyze_image(
        self, system_prompt: str, image_bytes: bytes, mime_type: str = "image/png"
    ) -> str:
        """
        Анализ изображения (vision). По умолчанию — не поддерживается;
        провайдеры с мультимодальностью переопределяют метод.
        """
        raise AIProviderError("Провайдер не поддерживает анализ изображений")


# -------------------------------------------------------------------
# Общие вспомогательные функции для OpenAI-совместимых API
# -------------------------------------------------------------------
def _normalize_chat_url(base_url: str) -> str:
    """
    Приводит адрес к полному эндпоинту OpenAI-совместимого chat-completions.

    В .env обычно указывают базовый адрес шлюза (например
    'https://host/' или 'https://host/v1'), а стучаться нужно в
    '.../v1/chat/completions'. Эта функция достраивает путь, если его нет,
    и не ломает адрес, если полный путь уже задан.
    """
    url = (base_url or "").strip().rstrip("/")
    if not url:
        return url
    # Уже полный путь — оставляем как есть.
    if url.endswith("/chat/completions"):
        return url
    # Базовый .../v1 — добавляем только хвост.
    if url.endswith("/v1"):
        return url + "/chat/completions"
    # Голый базовый адрес — добавляем стандартный путь целиком.
    return url + "/v1/chat/completions"


def _parse_openai_content(response: requests.Response) -> str:
    """
    Достаёт content из OpenAI-совместимого ответа.

    Отдельно ловит два частых случая, когда HTTP-код 200, но полезного
    ответа нет: шлюз вернул объект {"error": {...}} или пустой список choices.
    """
    try:
        data = response.json()
    except ValueError as e:
        raise AIProviderError(
            f"ИИ вернул не-JSON ответ: {response.text[:200]!r}"
        ) from e

    # Некоторые шлюзы отдают ошибку с кодом 200 в теле.
    if isinstance(data, dict) and data.get("error"):
        raise AIProviderError(f"ИИ вернул ошибку в теле ответа: {data['error']}")

    choices = data.get("choices") if isinstance(data, dict) else None
    if not choices:
        raise AIProviderError(
            f"В ответе ИИ нет choices: {response.text[:200]!r}"
        )

    content = (choices[0] or {}).get("message", {}).get("content", "")
    if not content or not content.strip():
        raise AIProviderError("ИИ вернул пустой content")
    return content


def _post_with_retries(url: str, **kwargs) -> requests.Response:
    """
    POST с повторами на временных сбоях (таймаут / обрыв / 5xx).

    На 4xx (например 401/404) повтор бессмысленен — сразу пробрасываем.
    Исчерпав попытки, пробрасываем последнюю сетевую ошибку.
    """
    last_exc: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 2):  # 1 основная + _MAX_RETRIES повторов
        try:
            response = requests.post(url, **kwargs)
        except (requests.Timeout, requests.ConnectionError) as e:
            last_exc = e
            log.warning(
                "Сетевая ошибка запроса к ИИ (попытка %d/%d): %s",
                attempt, _MAX_RETRIES + 1, e,
            )
            if attempt <= _MAX_RETRIES:
                time.sleep(_RETRY_BACKOFF * attempt)
                continue
            raise

        # HTTP-ответ получен. 5xx считаем временным и повторяем.
        if 500 <= response.status_code < 600 and attempt <= _MAX_RETRIES:
            log.warning(
                "ИИ вернул %d (попытка %d/%d), повтор",
                response.status_code, attempt, _MAX_RETRIES + 1,
            )
            time.sleep(_RETRY_BACKOFF * attempt)
            continue

        return response

    # Сюда попадаем только если все попытки были сетевыми ошибками.
    raise last_exc if last_exc else AIProviderError("Не удалось выполнить запрос к ИИ")


# -------------------------------------------------------------------
# Провайдер MagnitGPT (OpenAI-совместимый)
# -------------------------------------------------------------------
class MagnitGPTProvider(AIProvider):
    """
    Провайдер корпоративного ИИ MagnitGPT.
    Использует стандартный OpenAI-формат: /v1/chat/completions, Bearer-токен.
    """

    def __init__(self):
        raw_url = os.getenv("MAGNIT_API_URL")
        self._api_url = _normalize_chat_url(raw_url) if raw_url else None
        self._api_key = os.getenv("MAGNIT_API_KEY")
        self._model = os.getenv("MAGNIT_MODEL", "MagnitGPT")

        # Детерминированность для модерации: temperature 0.
        # MagnitGPT — reasoning-модель: она тратит токены на цепочку
        # рассуждений (reasoning_content) ДО финального ответа. Лимит должен
        # оставлять запас на рассуждения + короткую строку вердикта, иначе
        # ответ обрежется и content придёт пустым. Отсюда дефолт 1000.
        self._temperature = float(os.getenv("MAGNIT_TEMPERATURE", "0"))
        self._max_tokens = int(os.getenv("MAGNIT_MAX_TOKENS", "1000"))

        # MagnitGPT — reasoning-модель. По умолчанию глушим «размышления»
        # (enable_thinking=false): для модерации нужен короткий однострочный
        # вердикт, а не цепочка рассуждений — так быстрее и без риска, что
        # рассуждения съедят лимит токенов. Значение проброса — через шлюз
        # (chat_template_kwargs). Включить обратно: MAGNIT_ENABLE_THINKING=true.
        self._enable_thinking = (
            os.getenv("MAGNIT_ENABLE_THINKING", "false").strip().lower()
            in ("1", "true", "yes", "on")
        )

        # Анализ изображений (vision). Если модель шлюза не мультимодальна —
        # выставить MAGNIT_VISION=false, тогда картинки не будут отправляться
        # (и не будут удаляться из-за ошибок vision-запроса).
        self._vision = (
            os.getenv("MAGNIT_VISION", "true").strip().lower()
            in ("1", "true", "yes", "on")
        )

        if not self._api_url or not self._api_key:
            log.warning(
                "MAGNIT_API_URL или MAGNIT_API_KEY не заданы — MagnitGPT работать не будет"
            )
        else:
            log.info("MagnitGPT: эндпоинт=%s, модель=%s", self._api_url, self._model)

        # Поддержка прокси через переменные окружения.
        self._proxies = {
            "http": os.getenv("HTTP_PROXY"),
            "https": os.getenv("HTTPS_PROXY"),
        }
        # Убираем None-значения, чтобы requests не пытался использовать пустой прокси.
        self._proxies = {k: v for k, v in self._proxies.items() if v}

    def _chat_completion(self, messages: list, kind: str = "text") -> str:
        """
        Общий вызов chat/completions: собирает payload, шлёт запрос с
        повторами, разбирает ответ. Используется и для текста, и для vision —
        отличаются только messages. kind нужен лишь для понятного лога.
        """
        if not self._api_url or not self._api_key:
            raise AIProviderError(
                "MagnitGPT не настроен: проверьте переменные окружения "
                "MAGNIT_API_URL и MAGNIT_API_KEY"
            )

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            # Проброс на шлюз LiteLLM: отключаем reasoning-режим модели.
            "chat_template_kwargs": {"enable_thinking": self._enable_thinking},
        }

        log.debug("Запрос к MagnitGPT (%s): URL=%s, модель=%s", kind, self._api_url, self._model)

        try:
            response = _post_with_retries(
                self._api_url,
                headers=headers,
                json=payload,
                proxies=self._proxies if self._proxies else None,
                verify=False,   # отключаем проверку сертификата (если самоподписанный)
                timeout=_CHAT_TIMEOUT,
            )
            response.raise_for_status()
        except requests.RequestException as e:
            # Тело ответа при HTTP-ошибке (401/404/...) очень помогает в диагностике.
            body = ""
            resp = getattr(e, "response", None)
            if resp is not None:
                body = f" | код={resp.status_code}, тело={resp.text[:500]!r}"
            log.error(
                "Ошибка запроса к MagnitGPT (%s): %s | URL=%s%s",
                kind, type(e).__name__, self._api_url, body,
            )
            raise AIProviderError(f"MagnitGPT недоступен: {e}") from e

        return _parse_openai_content(response)

    def analyze(self, system_prompt: str, user_text: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]
        return self._chat_completion(messages, kind="text")

    def analyze_image(
        self, system_prompt: str, image_bytes: bytes, mime_type: str = "image/png"
    ) -> str:
        if not self._vision:
            raise AIProviderError("Анализ изображений отключён (MAGNIT_VISION=false)")
        if not image_bytes:
            raise AIProviderError("Пустое изображение")

        # OpenAI-совместимый vision-формат: изображение как data-URI в base64.
        mime = mime_type or "image/png"
        b64 = base64.b64encode(image_bytes).decode("ascii")
        data_uri = f"data:{mime};base64,{b64}"

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Проанализируй это изображение по правилам."},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
        ]
        return self._chat_completion(messages, kind="vision")


# -------------------------------------------------------------------
# Провайдер GigaChat (оставлен для обратной совместимости, если нужен)
# -------------------------------------------------------------------
class GigaChatProvider(AIProvider):
    """
    Провайдер GigaChat (Сбер). Оставлен для возможности переключения.
    """

    _OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    _CHAT_URL = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"

    def __init__(self):
        self._auth = os.getenv("GH_AUTH")
        self._scope = os.getenv("GH_SCOPE")
        self._model = os.getenv("GH_MODEL", "GigaChat")
        self._token: str | None = None
        self._token_expires_at: float = 0.0

        if not self._auth or not self._scope:
            log.warning("GH_AUTH / GH_SCOPE не заданы — GigaChat работать не будет")

    def _get_access_token(self) -> str:
        if not self._auth or not self._scope:
            raise AIProviderError(
                "GigaChat не настроен: проверьте GH_AUTH и GH_SCOPE"
            )

        now = time.time()
        if self._token and now < self._token_expires_at - 60:
            return self._token

        try:
            response = _post_with_retries(
                self._OAUTH_URL,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/json",
                    "RqUID": _new_rquid(),
                    "Authorization": f"Basic {self._auth}",
                },
                data=f"scope={self._scope}",
                verify=False,
                timeout=_AUTH_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as e:
            log.exception("Ошибка авторизации в GigaChat (получение токена)")
            raise AIProviderError(f"GigaChat: не удалось получить токен: {e}") from e
        except ValueError as e:
            raise AIProviderError("GigaChat: не-JSON ответ при авторизации") from e

        token = data.get("access_token")
        if not token:
            raise AIProviderError(f"GigaChat: в ответе нет access_token: {data}")
        self._token = token

        expires_at_ms = data.get("expires_at")
        if expires_at_ms:
            self._token_expires_at = float(expires_at_ms) / 1000.0
        else:
            self._token_expires_at = now + 25 * 60

        log.info(
            "Получен новый токен GigaChat, действует до %s",
            time.strftime("%H:%M:%S", time.localtime(self._token_expires_at)),
        )
        return self._token

    def analyze(self, system_prompt: str, user_text: str) -> str:
        access_token = self._get_access_token()

        try:
            response = _post_with_retries(
                self._CHAT_URL,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "Authorization": f"Bearer {access_token}",
                },
                json={
                    "model": self._model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_text},
                    ],
                    "profanity_check": True,
                },
                verify=False,
                timeout=_CHAT_TIMEOUT,
            )
            response.raise_for_status()
        except requests.RequestException as e:
            log.exception("Ошибка запроса к GigaChat (модерация текста)")
            raise AIProviderError(f"GigaChat недоступен: {e}") from e

        return _parse_openai_content(response)


# -------------------------------------------------------------------
# Вспомогательные функции
# -------------------------------------------------------------------
def _new_rquid() -> str:
    """Уникальный идентификатор запроса для заголовка RqUID (GigaChat)."""
    import uuid
    return str(uuid.uuid4())


# -------------------------------------------------------------------
# Фабрика провайдеров
# -------------------------------------------------------------------
_provider: AIProvider | None = None
_provider_lock = threading.Lock()

def create_provider() -> AIProvider:
    """
    Возвращает провайдера согласно переменной окружения AI_PROVIDER.
    Поддерживаемые значения:
      - 'magnit'   -> MagnitGPTProvider
      - 'gigachat' -> GigaChatProvider (по умолчанию, если не указано)
    """
    name = os.getenv("AI_PROVIDER", "gigachat").lower()

    if name == "magnit":
        return MagnitGPTProvider()
    if name == "gigachat":
        return GigaChatProvider()

    raise ValueError(f"Неизвестный AI_PROVIDER: '{name}'. Допустимо: 'magnit', 'gigachat'.")

def get_provider() -> AIProvider:
    """Ленивая потокобезопасная инициализация singleton-провайдера."""
    global _provider
    if _provider is None:
        with _provider_lock:
            if _provider is None:  # повторная проверка под замком
                _provider = create_provider()
    return _provider
