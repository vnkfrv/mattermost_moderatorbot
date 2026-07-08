import ssl
import asyncio
import logging

import websockets
import mattermostdriver.websocket as mm_websocket

log = logging.getLogger("michael-bot")

# Пауза между попытками переподключения WebSocket (сек).
_RECONNECT_DELAY = 5


async def patched_connect(self, event_handler):
    context = ssl.create_default_context(
        purpose=ssl.Purpose.SERVER_AUTH
    )  # правильный SSL контекст
    context.check_hostname = False  # не проверяем hostname сертификата
    context.verify_mode = ssl.CERT_NONE  # не проверяем сам сертификат

    url = f"wss://{self.options['url']}:{self.options['port']}{self.options['basepath']}/websocket"  # адрес WebSocket

    self._alive = True  # флаг что бот работает
    while self._alive:  # крутимся пока бот жив
        try:
            async with websockets.connect(
                url, ssl=context
            ) as websocket:  # открываем соединение
                await self._authenticate_websocket(
                    websocket, event_handler
                )  # авторизуемся в WebSocket
                await self._start_loop(websocket, event_handler)  # слушаем сообщения
        except asyncio.CancelledError:
            # Штатная остановка (Ctrl+C / завершение) — не логируем как ошибку.
            self._alive = False
            raise
        except Exception as e:
            log.warning(
                "WebSocket оборвался (%s: %s), переподключение через %d с",
                type(e).__name__, e, _RECONNECT_DELAY,
            )  # выводим причину обрыва
            await asyncio.sleep(_RECONNECT_DELAY)  # ждём и переподключаемся


def sslapply():
    mm_websocket.Websocket.connect = patched_connect
