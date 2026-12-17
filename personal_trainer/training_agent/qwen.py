import json
import os


def select_workout(context):
    try:
        from dotenv import load_dotenv
        from openai import OpenAI, OpenAIError
    except ImportError as error:
        raise RuntimeError("установите зависимости из requirements.txt") from error

    load_dotenv()
    api_key = os.getenv("YANDEX_API_KEY") or os.getenv("YANDEX_AI_API_KEY")
    folder_id = os.getenv("YANDEX_FOLDER_ID")
    if not api_key or not folder_id:
        raise RuntimeError(
            "заполните YANDEX_API_KEY (или YANDEX_AI_API_KEY) и YANDEX_FOLDER_ID в .env"
        )

    model = os.getenv("YANDEX_MODEL_URI") or f"gpt://{folder_id}/qwen3.6-35b-a3b/latest"
    try:
        with OpenAI(
            api_key=api_key,
            project=folder_id,
            base_url="https://ai.api.cloud.yandex.net/v1",
            timeout=30,
            max_retries=0,
        ) as client:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Выбери одну тренировку для пользователя с учётом цели, "
                            "сигналов и допустимых вариантов. Допустимы только ключи "
                            "allowed_workouts. Верни JSON-объект только с ключом "
                            "workout_type. Не добавляй физиологических оценок, "
                            "чисел или инструкций по выполнению тренировки."
                        ),
                    },
                    {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
                ],
                response_format={"type": "json_object"},
                reasoning_effort="none",
                max_completion_tokens=1024,
            )
    except OpenAIError as error:
        raise RuntimeError(f"ошибка AI Studio ({type(error).__name__})") from error

    if not response.choices:
        raise RuntimeError("AI Studio не вернула вариант ответа")
    choice = response.choices[0]
    if choice.finish_reason != "stop":
        raise RuntimeError(f"AI Studio вернула незавершённый ответ (finish_reason={choice.finish_reason})")
    try:
        result = json.loads(choice.message.content or "")
    except (TypeError, ValueError) as error:
        raise RuntimeError("AI Studio вернула некорректный JSON") from error
    if not isinstance(result, dict) or result.keys() != {"workout_type"}:
        raise RuntimeError("ответ AI Studio нарушает контракт")
    return result["workout_type"]
