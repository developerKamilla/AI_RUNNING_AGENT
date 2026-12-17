"""Память агента.

Память хранится в отдельных JSON-файлах по одному на пользователя в каталоге
``memory/``. Разделяется на два уровня:

* **краткосрочная** — история сообщений чата (``history``);
* **долговременная** — профиль здоровья, последняя рекомендация и факты,
  которые переживают создание нового чата (``profile``, ``facts``).

Модуль не требует внешней БД, поэтому проект остаётся простым для запуска.
"""

import json
import os
import re
import threading
from datetime import datetime, timezone

MEMORY_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "memory",
)

MAX_HISTORY = 200

_LOCK = threading.RLock()

_USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

os.makedirs(MEMORY_DIR, exist_ok=True)


def _now():
    return datetime.now(timezone.utc).isoformat()


def safe_user_id(user_id):
    """Приводит идентификатор пользователя к безопасному виду.

    Идентификатор используется как имя файла, поэтому запрещаем всё,
    кроме латиницы, цифр, дефиса и подчёркивания.
    """
    if user_id is None:
        raise ValueError("Не указан идентификатор пользователя.")

    user_id = str(user_id).strip()

    if not _USER_ID_RE.match(user_id):
        raise ValueError(
            "Идентификатор пользователя может содержать только латиницу, "
            "цифры, дефис и подчёркивание (до 64 символов)."
        )

    return user_id


def _path(user_id):
    return os.path.join(MEMORY_DIR, f"{safe_user_id(user_id)}.json")


def new_memory(user_id):
    return {
        "user_id": safe_user_id(user_id),
        "created_at": _now(),
        "updated_at": _now(),
        "profile": None,
        "last_recommendation": None,
        "facts": [],
        "history": [],
    }


def load_memory(user_id):
    """Читает память пользователя, создавая пустую при первом обращении."""
    path = _path(user_id)

    with _LOCK:
        if not os.path.exists(path):
            return new_memory(user_id)

        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, ValueError):
            return new_memory(user_id)

    if not isinstance(data, dict):
        return new_memory(user_id)

    data.setdefault("user_id", safe_user_id(user_id))
    data.setdefault("created_at", _now())
    data.setdefault("updated_at", _now())
    data.setdefault("profile", None)
    data.setdefault("last_recommendation", None)
    data.setdefault("facts", [])
    data.setdefault("history", [])

    return data


def save_memory(user_id, data):
    path = _path(user_id)
    data["user_id"] = safe_user_id(user_id)
    data["updated_at"] = _now()

    with _LOCK:
        tmp_path = path + ".tmp"

        with open(tmp_path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

        os.replace(tmp_path, path)

    return data


def append_message(user_id, role, content, extra=None):
    """Добавляет сообщение в краткосрочную память (история чата)."""
    data = load_memory(user_id)

    message = {
        "role": role,
        "content": content,
        "ts": _now(),
    }

    if extra:
        message.update(extra)

    data["history"].append(message)

    if len(data["history"]) > MAX_HISTORY:
        data["history"] = data["history"][-MAX_HISTORY:]

    save_memory(user_id, data)
    return message


def get_history(user_id, limit=20):
    data = load_memory(user_id)

    if limit is None or limit <= 0:
        return list(data["history"])

    return data["history"][-limit:]


def set_profile(user_id, profile):
    """Сохраняет долговременный профиль здоровья/предпочтений."""
    data = load_memory(user_id)
    data["profile"] = profile
    save_memory(user_id, data)
    return profile


def get_profile(user_id):
    return load_memory(user_id).get("profile")


def set_last_recommendation(user_id, recommendation):
    data = load_memory(user_id)
    data["last_recommendation"] = recommendation
    save_memory(user_id, data)
    return recommendation


def add_fact(user_id, fact):
    """Добавляет долговременный факт о пользователе (без дублей)."""
    data = load_memory(user_id)
    fact = str(fact).strip()

    if fact and fact not in data["facts"]:
        data["facts"].append(fact)

    save_memory(user_id, data)
    return fact


def list_facts(user_id):
    return list(load_memory(user_id)["facts"])


def clear_history(user_id):
    """Очищает краткосрочную память, сохраняя долговременные данные."""
    data = load_memory(user_id)
    data["history"] = []
    save_memory(user_id, data)
    return data


def clear_all(user_id):
    """Полностью удаляет файл памяти пользователя."""
    path = _path(user_id)

    with _LOCK:
        if os.path.exists(path):
            os.remove(path)

    return True
