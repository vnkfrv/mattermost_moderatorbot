"""
Утилита для ручного теста модерации изображений.

Берёт файл-картинку, кодирует в base64 и собирает vision_payload.json
в том же формате, что бот отправляет в MagnitGPT.

Использование:
    python make_vision_payload.py <путь_к_картинке>

Затем:
    curl -sk $MAGNIT_API_URL -H "Content-Type: application/json" \
         -H "Authorization: Bearer $KEY" -d @vision_payload.json | python3 -m json.tool
"""

import sys
import json
import base64
import mimetypes

from moderation import IMAGE_SYSTEM_PROMPT


def main() -> None:
    if len(sys.argv) < 2:
        print("Укажи путь к картинке: python make_vision_payload.py image.png")
        sys.exit(1)

    path = sys.argv[1]
    with open(path, "rb") as f:
        data = f.read()

    mime = mimetypes.guess_type(path)[0] or "image/png"
    b64 = base64.b64encode(data).decode("ascii")

    payload = {
        "model": "MagnitGPT",
        "messages": [
            {"role": "system", "content": IMAGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Проанализируй это изображение по правилам."},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            },
        ],
        "temperature": 0,
        "max_tokens": 1000,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    with open("vision_payload.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    print(f"vision_payload.json готов: {path} ({mime}, {len(data)} байт, {len(b64)} b64-символов)")


if __name__ == "__main__":
    main()
