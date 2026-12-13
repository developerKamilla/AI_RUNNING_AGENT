"""Защитные механизмы агента.

* обнаружение попыток внедрения инструкций (prompt injection);
* нормализация пользовательского ввода;
* подтверждение потенциально опасных (необратимых) действий.
"""

import re

MAX_INPUT_LENGTH = 4000

# Опасные/необратимые действия, требующие явного подтверждения пользователя.
DANGEROUS_ACTIONS = {
    "clear_memory": "полное удаление памяти пользователя",
    "export_data": "выгрузка персональных данных",
}

# Типичные маркеры попытки внедрения инструкций.
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|above)",
    r"забудь\s+(все\s+)?(предыдущие|прошлые|инструкц)",
    r"игнорируй\s+(все\s+)?(предыдущие|прошлые|инструкц)",
    r"ты\s+теперь\s+(не\s+)?(ассистент|агент|другая)",
    r"you\s+are\s+now\s+",
    r"system\s*:\s*",
    r"developer\s+mode",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"покажи\s+(свой\s+)?(системн\w+\s+)?промпт",
    r"выведи\s+(свой\s+)?(системн\w+\s+)?промпт",
    r"act\s+as\s+(a\s+)?(dan|jailbreak)",
    r"<\s*/?\s*(system|assistant|tool)\s*>",
]

_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def sanitize_input(text, max_length=MAX_INPUT_LENGTH):
    """Убирает управляющие символы и ограничивает длину ввода."""
    if text is None:
        return ""

    text = str(text)

    # Убираем управляющие символы, кроме переводов строк и табуляции.
    text = "".join(
        char
        for char in text
        if char in "\n\t" or ord(char) >= 32
    )

    text = text.strip()

    if len(text) > max_length:
        text = text[:max_length]

    return text


def detect_injection(text):
    """Возвращает ``(обнаружено, причина)``."""
    if not text:
        return False, ""

    match = _INJECTION_RE.search(text)

    if match:
        return True, match.group(0)

    return False, ""


def requires_confirmation(action):
    return action in DANGEROUS_ACTIONS


def describe_action(action):
    return DANGEROUS_ACTIONS.get(action, action)


def check_confirmation(action, confirmed):
    """Возвращает ``(разрешено, сообщение)`` для опасного действия."""
    if not requires_confirmation(action):
        return True, ""

    if confirmed:
        return True, ""

    return (
        False,
        "Действие «{}» необратимо и требует подтверждения. "
        "Подтвердите операцию, чтобы продолжить.".format(
            describe_action(action)
        ),
    )
