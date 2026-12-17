
import os
import json
import re

from openai import OpenAI


def get_client():
    api_key = os.getenv("YANDEX_AI_API_KEY")
    folder_id = os.getenv("YANDEX_FOLDER_ID")

    if not api_key:
        raise RuntimeError("Не задан YANDEX_AI_API_KEY")

    if not folder_id:
        raise RuntimeError("Не задан YANDEX_FOLDER_ID")

    return OpenAI(
        api_key=api_key,
        base_url="https://ai.api.cloud.yandex.net/v1",
        project=folder_id,
        timeout=90.0,
        max_retries=1,
    )


def ask_qwen_json(system_prompt, user_prompt):
    """Отправляет запрос Qwen и получает JSON."""

    folder_id = os.getenv("YANDEX_FOLDER_ID")
    model = os.getenv(
        "YANDEX_MODEL",
        "qwen3.6-35b-a3b"
    )

    client = get_client()

    print(f"\n[QWEN] Отправка запроса модели: {model}")

    response = client.chat.completions.create(
        model=f"gpt://{folder_id}/{model}",

        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],

        temperature=0.2,

        max_tokens=1200,

        # Отключаем рассуждения для коротких JSON-задач
        reasoning_effort="none",

        # Просим модель возвращать корректный JSON
        response_format={
            "type": "json_object"
        },
    )

    if not response.choices:
        raise ValueError("Qwen вернула ответ без choices")

    choice = response.choices[0]
    message = choice.message

    content = message.content

    # Диагностика пустого ответа
    if not content:
        refusal = getattr(message, "refusal", None)

        usage = (
            response.usage.model_dump()
            if response.usage
            else None
        )

        raise ValueError(
            "Qwen вернула пустой текст. "
            f"finish_reason={choice.finish_reason}; "
            f"refusal={refusal}; "
            f"usage={usage}"
        )

    # Если API вернул текст частями
    if isinstance(content, list):
        content = "".join(
            part.text
            for part in content
            if getattr(part, "text", None)
        )

    content = content.strip()

    print("[QWEN] Ответ получен.")
    print("[QWEN] Длина ответа:", len(content))

    # Убираем Markdown-обёртку, если она присутствует
    content = re.sub(
        r"```(?:json)?",
        "",
        content,
        flags=re.IGNORECASE
    ).replace("```", "").strip()

    # Извлекаем JSON
    match = re.search(
        r"\{.*\}",
        content,
        re.DOTALL
    )

    if not match:
        raise ValueError(
            f"Qwen не вернула JSON: {content[:1000]}"
        )

    try:
        result = json.loads(match.group(0))

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Некорректный JSON от Qwen: {content[:1000]}"
        ) from error

    if not isinstance(result, dict):
        raise ValueError("Ожидался JSON-объект")

    print("[QWEN] JSON успешно обработан.")

    return result
