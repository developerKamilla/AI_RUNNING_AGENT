
"""Защитные механизмы агента."""

import re

MAX_INPUT_LENGTH = 4000

DANGEROUS_ACTIONS = {
    "clear_memory": "полное удаление памяти пользователя",
    "export_data": "выгрузка персональных данных",
}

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

_INJECTION_RE = re.compile(
    "|".join(_INJECTION_PATTERNS),
    re.IGNORECASE,
)


def sanitize_input(text, max_length=MAX_INPUT_LENGTH):
    """Нормализует пользовательский ввод."""
    if text is None:
        return ""

    text = str(text)

    text = "".join(
        char for char in text
        if char in "\n\t" or ord(char) >= 32
    )

    return text.strip()[:max_length]


def detect_injection(text):
    """Проверяет текст на известные маркеры prompt injection."""
    if not text:
        return False, ""

    match = _INJECTION_RE.search(str(text))

    if match:
        return True, match.group(0)

    return False, ""


def requires_confirmation(action):
    return action in DANGEROUS_ACTIONS


def describe_action(action):
    return DANGEROUS_ACTIONS.get(action, action)


def check_confirmation(action, confirmed):
    """Проверяет наличие подтверждения опасного действия."""
    if not requires_confirmation(action):
        return True, ""

    if confirmed is True:
        return True, ""

    return (
        False,
        "Действие «{}» требует явного подтверждения. "
        "Подтвердите операцию, чтобы продолжить.".format(
            describe_action(action)
        ),
    )
