"""Агент-ассистент Route AI.

Агент объединяет несколько «инструментов» и умеет:

* отвечать **со ссылками на источники** (сигналы профиля, найденные места,
  данные памяти);
* держать **память** между чатами (профиль и факты переживают «новый чат»);
* **отказываться** выполнять необратимые действия без подтверждения;
* безопасно обрабатывать **атаки** (внедрение инструкций) и **ошибки
  инструментов** (геокодер, модель, Garmin).

Агент намеренно не зависит от Flask, поэтому его легко тестировать.
"""

import difflib
import os
import re
import sys

from route_ai import guardrails, memory

# Вложенный проект «агент тренера» лежит в отдельном каталоге.
_TRAINING_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "personal_trainer",
)

# Реестр инструментов агента (используется в интерфейсе и документации).
TOOLS = {
    "geocode": {
        "title": "Поиск места",
        "description": "Находит координаты адреса через Nominatim (OSM).",
        "source": "route_ai/geocode.py",
    },
    "recommend_workout": {
        "title": "Рекомендация тренировки",
        "description": "Подбирает тренировку по профилю здоровья и правилам "
                       "(при желании — с помощью Qwen в Yandex AI Studio).",
        "source": "personal_trainer/training_agent/core.py",
    },
    "recall_memory": {
        "title": "Чтение памяти",
        "description": "Возвращает сохранённый профиль и факты о пользователе.",
        "source": "route_ai/memory.py",
    },
    "route_help": {
        "title": "Справка по маршрутам",
        "description": "Объясняет, как строится прогулочный маршрут по контуру.",
        "source": "route_ai/optimizer.py",
    },
}

ROLES = [
    {
        "name": "Оркестратор (Python)",
        "description": "Строит реальные маршруты по OSM, считает score и "
                       "перебирает варианты. Управляет циклом оптимизации.",
    },
    {
        "name": "Планировщик (Qwen)",
        "description": "По описанию контура и целевой длине предлагает "
                       "начальную геометрию маршрута (JSON-параметры).",
    },
    {
        "name": "Критик (Qwen)",
        "description": "Анализирует результаты и предлагает новые кандидаты, "
                       "чтобы приблизить длину и сохранить форму.",
    },
    {
        "name": "Тренер (rules + Qwen)",
        "description": "Считает готовность по правилам и подбирает тренировку; "
                       "Qwen выбирает только тип из допустимых вариантов.",
    },
    {
        "name": "Ассистент (агент)",
        "description": "Ведёт диалог, вызывает инструменты, хранит память, "
                       "следит за безопасностью и объясняет источники.",
    },
]


def _ensure_training_path():
    if _TRAINING_DIR not in sys.path:
        sys.path.insert(0, _TRAINING_DIR)


def get_training_api():
    """Ленивая загрузка API агента-тренера."""
    _ensure_training_path()
    from training_agent.core import SIGNALS, recommend

    return SIGNALS, recommend


def recommend_workout_tool(profile, use_qwen=False):
    """Инструмент: рекомендация тренировки.

    Возвращает ``(workout, trace)``. При ``use_qwen`` подключается выбор
    модели; если ключей нет — агент тренера сам откатывается к правилам.
    """
    SIGNALS, recommend = get_training_api()

    selector = None

    if use_qwen:
        from training_agent.qwen import select_workout

        selector = select_workout

    workout, trace = recommend(profile, selector)
    return workout, trace, SIGNALS


def _source(kind, title, detail=""):
    return {"type": kind, "title": title, "detail": detail}


def _workout_sources(trace, signals_map):
    sources = []

    for signal in trace.get("signals", []):
        sources.append(
            _source("signal", signal, signals_map.get(signal, signal))
        )

    features = trace.get("features", {})
    labels = {
        "sleep_hours": "Сон, ч",
        "resting_hr_change": "Δ пульса покоя",
        "hrv_change_pct": "Δ HRV, %",
        "weekly_running_km": "Бег за 7 дней, км",
        "baseline_weekly_km": "Базовый объём, км",
        "weekly_load_ratio": "Отношение объёма",
        "source_readiness": "Готовность от источника",
    }

    for key, label in labels.items():
        value = features.get(key)

        if value is not None:
            sources.append(
                _source("metric", label, str(value))
            )

    return sources


# Разумный потолок длинной пробежки под цель (км).
GOAL_LONG_RUN_KM = {
    "general_fitness": 8,
    "5k": 8,
    "10k": 14,
    "half_marathon": 22,
    "marathon": 32,
}

GOAL_LABELS = {
    "general_fitness": "общая форма",
    "5k": "5 км",
    "10k": "10 км",
    "half_marathon": "полумарафон",
    "marathon": "марафон",
}


def _analyze_history(profile):
    """Достаёт из журнала тренировок лучшую и суммарную дистанции."""
    workouts = profile.get("workouts") or []
    distances = []

    for workout in workouts:
        if isinstance(workout, dict):
            value = workout.get("running_km")

            if isinstance(value, (int, float)) and value > 0:
                distances.append(float(value))

    return {
        "longest_km": max(distances) if distances else None,
        "total_km": round(sum(distances), 1) if distances else 0.0,
        "sessions": len(distances),
    }


def _detect_dangerous(message):
    text = message.casefold()

    memory_words = (
        "память", "историю", "история", "данные", "профиль", "аккаунт",
        "про меня", "обо мне", "всё про", "все про",
    )
    reset_words = (
        "очист", "удали", "удал", "сброс", "забудь", "стереть",
        "delete", "clear", "reset",
    )

    has_memory = any(word in text for word in memory_words)
    has_reset = any(word in text for word in reset_words)
    has_all = "всё" in text or "все " in text or "всем" in text

    if has_reset and (has_memory or has_all):
        return "clear_memory"

    return None


def _normalize(text):
    return re.sub(r"[^а-яa-z0-9\s]", " ", str(text).casefold().replace("ё", "е"))


def _fuzzy_contains(words, keywords, cutoff=0.82):
    """Ищет ключевые слова с учётом опечаток (близкие строки)."""
    for word in words:
        if len(word) < 4:
            continue
        if word in keywords:
            return True
        if difflib.get_close_matches(word, keywords, n=1, cutoff=cutoff):
            return True
    return False


def _parse_distance_km(message):
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*км", _normalize(message))
    if match:
        value = float(match.group(1).replace(",", "."))
        if 1 <= value <= 100:
            return value
    return None


def _classify(message):
    text = _normalize(message)
    words = re.findall(r"[а-яa-z0-9]+", text)

    # Вопросы о возможности нагрузки: «смогу ли», «осилю», «можно ли».
    capability_markers = (
        "смогу", "могу ли", "осилю", "выдержу", "потяну", "стоит ли",
        "можно ли", "готов ли", "в состоянии",
    )
    if any(marker in text for marker in capability_markers):
        return "capability"

    groups = {
        "recommend_workout": [
            "тренировка", "тренировку", "пробежка", "пробежку", "бег", "рекомендация",
            "рекомендацию", "нагрузка", "нагрузку", "восстановление", "готовность",
            "интервал", "темпов", "интенсив",
        ],
        "recall_memory": ["память", "напомни", "история", "историю", "профиль", "знаешь"],
        "geocode": ["найди", "найти", "адрес", "координаты", "локация", "место", "где"],
        "route_help": ["маршрут", "контур", "карта", "прогулка"],
    }

    for intent in ("recommend_workout", "recall_memory", "geocode", "route_help"):
        keywords = groups[intent]
        if any(keyword in text for keyword in keywords) or _fuzzy_contains(words, keywords):
            return intent

    return "help"


def _extract_address(message):
    text = message.strip()

    for prefix in ("найди ", "где находится ", "адрес ", "покажи "):
        low = text.casefold()

        if low.startswith(prefix):
            text = text[len(prefix):]
            break

    return text.strip(" ?.!«»\"'")


def _handle_workout(user_id, profile, use_qwen):
    if not profile:
        return {
            "answer": (
                "Чтобы подобрать тренировку, заполните данные на вкладке "
                "«Тренировка» (вручную или с часов Garmin) — я сохраню их "
                "в память и подберу нагрузку."
            ),
            "sources": [],
            "tool": "recommend_workout",
            "needs_profile": True,
        }

    workout, trace, signals_map = recommend_workout_tool(profile, use_qwen)

    memory.set_profile(user_id, profile)
    memory.set_last_recommendation(user_id, workout)

    sources = _workout_sources(trace, signals_map)

    history = _analyze_history(profile)
    goal = profile.get("user_goal") or "general_fitness"
    goal_ceiling = GOAL_LONG_RUN_KM.get(goal, 10)
    longest = history["longest_km"]

    sources.append(_source("metric", "Цель", GOAL_LABELS.get(goal, goal)))
    if longest is not None:
        sources.append(_source("metric", "Максимальная недавняя пробежка, км", f"{longest:g}"))

    score = trace.get("readiness_score")
    score_text = "нет данных для полной оценки" if score is None else str(score)

    target_hr = workout.get("target_hr")
    hr_text = f", целевой пульс {target_hr}" if target_hr else ""

    # Предупреждаем, если рекомендованная дистанция сильно опережает форму.
    try:
        recommended_km = float(workout.get("distance_km") or 0)
    except (TypeError, ValueError):
        recommended_km = 0.0

    caution = ""
    if recommended_km and (
        (longest is not None and recommended_km > longest * 1.5)
        or recommended_km > goal_ceiling * 1.5
    ):
        caution = (
            "\n⚠️ Дистанция выше вашей текущей формы и цели — лучше уменьшить "
            "или разбить на этапы."
        )

    answer = (
        f"Рекомендую тренировку «{workout['workout_type']}»: "
        f"{workout['distance_km']} км, около {workout['duration_min']} мин"
        f"{hr_text}.\n"
        f"Цель: {GOAL_LABELS.get(goal, goal)}.\n"
        f"Оценка готовности: {score_text}.\n"
        f"Обоснование: {workout.get('reason', '')}"
        f"{caution}\n"
        f"Источники (сигналы, цель и метрики) — ниже."
    )

    return {
        "answer": answer,
        "sources": sources,
        "tool": "recommend_workout",
        "workout": workout,
        "trace": {
            "readiness_score": score,
            "signals": trace.get("signals"),
            "selection": trace.get("selection"),
            "goal": goal,
            "longest_km": longest,
        },
    }


def _handle_recall(user_id):
    data = memory.load_memory(user_id)
    profile = data.get("profile")
    last = data.get("last_recommendation")
    facts = data.get("facts", [])

    lines = []
    sources = []

    if profile:
        lines.append(
            "Профиль сохранён: сон {sleep} ч, пульс покоя {rhr}, цель {goal}.".format(
                sleep=profile.get("sleep_hours", "—"),
                rhr=profile.get("resting_hr", "—"),
                goal=profile.get("user_goal", "—"),
            )
        )
        sources.append(_source("memory", "Профиль пользователя", "сохранён в памяти"))
    else:
        lines.append("Профиль пока не сохранён.")

    if last:
        lines.append(
            "Последняя рекомендация: {}.".format(last.get("workout_type"))
        )
        sources.append(
            _source("memory", "Последняя рекомендация", str(last.get("workout_type")))
        )

    if facts:
        lines.append("Факты: " + "; ".join(facts))
        sources.extend(_source("fact", "Факт", fact) for fact in facts)

    answer = "Из памяти:\n- " + "\n- ".join(lines) if lines else "Память пуста."

    return {
        "answer": answer,
        "sources": sources,
        "tool": "recall_memory",
        "memory_used": True,
    }


def _handle_geocode(message, user_id):
    from route_ai.geocode import geocode_address

    address = _extract_address(message)

    if not address:
        return {
            "answer": "Укажите адрес, например: «найди Красная площадь, Москва».",
            "sources": [],
            "tool": "geocode",
        }

    result = geocode_address(address)

    if result is None:
        return {
            "answer": f"Место «{address}» не найдено. Проверьте адрес.",
            "sources": [],
            "tool": "geocode",
        }

    source = _source(
        "geocoder",
        result["display_name"],
        f"{result['lat']:.5f}, {result['lon']:.5f}",
    )

    answer = (
        f"Найдено: {result['display_name']} "
        f"({result['lat']:.5f}, {result['lon']:.5f})."
    )

    memory.add_fact(user_id, f"Интересовался местом: {result['display_name']}")

    return {
        "answer": answer,
        "sources": [source],
        "tool": "geocode",
        "location": result,
    }


def _handle_route_help():
    answer = (
        "Маршрут строится по контуру изображения: OpenCV выделяет контур, "
        "оркестратор перебирает геометрию и строит реальные пешеходные пути "
        "по OpenStreetMap, Qwen-планировщик и критик предлагают новые "
        "параметры, затем выбирается лучший score. Откройте вкладку "
        "«Маршрут», выберите место, загрузите картинку и задайте длину."
    )
    sources = [
        _source("module", "route_ai/optimizer.py", "оркестратор оптимизации"),
        _source("module", "route_ai/osm_router.py", "построение пути по OSM"),
    ]
    return {"answer": answer, "sources": sources, "tool": "route_help"}


def _handle_capability(message, user_id, profile, use_qwen):
    """Отвечает на вопросы о нагрузке: «смогу ли пробежать X», «можно ли интервалы»."""
    if not profile:
        return {
            "answer": (
                "Чтобы ответить про нагрузку, заполните данные на вкладке "
                "«Тренировка» (вручную или с часов Garmin) — я сохраню их "
                "в память."
            ),
            "sources": [],
            "tool": "capability",
            "needs_profile": True,
        }

    workout, trace, signals_map = recommend_workout_tool(profile, use_qwen)

    memory.set_profile(user_id, profile)
    memory.set_last_recommendation(user_id, workout)

    score = trace.get("readiness_score")
    allowed = list(trace.get("allowed_types") or [])
    signals = trace.get("signals") or []
    sources = _workout_sources(trace, signals_map)

    history = _analyze_history(profile)
    goal = profile.get("user_goal") or "general_fitness"
    goal_ceiling = GOAL_LONG_RUN_KM.get(goal, 10)
    longest = history["longest_km"]

    sources.append(_source("metric", "Цель", GOAL_LABELS.get(goal, goal)))
    if longest is not None:
        sources.append(_source("metric", "Максимальная недавняя пробежка, км", f"{longest:g}"))
    if history["sessions"]:
        sources.append(_source("metric", "Суммарный объём в журнале, км", f"{history['total_km']:g}"))

    text = _normalize(message)
    wants_hard = any(
        word in text
        for word in ("интенсив", "интервал", "темпов", "тяжел", "тяжёл", "сильн", "быстр")
    )
    distance = _parse_distance_km(message)
    hard_ok = any(kind in allowed for kind in ("interval", "tempo"))
    low_readiness = score is not None and score < 60

    def distance_verdict(value):
        # Безопасный предел одиночной пробежки: не выше цели и не более чем
        # на четверть выше лучшей недавней пробежки.
        if longest is not None:
            safe_limit = min(goal_ceiling, longest * 1.25)
        else:
            safe_limit = goal_ceiling * 0.6

        if value <= safe_limit:
            return "Да", f"{value:g} км — посильно, но в лёгком темпе."

        if longest is not None and value > longest * 2:
            return "Нет", (
                f"{value:g} км — это более чем вдвое больше вашей лучшей недавней "
                f"пробежки ({longest:g} км). Такой скачок опасен: риск травмы и перегрузки."
            )

        if value > goal_ceiling * 1.5:
            return "Нет", (
                f"{value:g} км — слишком много для вашей цели "
                f"({GOAL_LABELS.get(goal, goal)}). Наращивайте постепенно."
            )

        return "На грани", (
            f"{value:g} км — на грани текущей формы: только постепенно и без спешки."
        )

    if wants_hard:
        if low_readiness or not hard_ok:
            verdict = "Нет"
            detail = (
                "Интенсивную нагрузку (интервалы/темп) сейчас не рекомендую — "
                "предложу лёгкую или восстановительную."
            )
        else:
            verdict = "Да"
            detail = "Интенсивная тренировка (темп/интервалы) допустима."
    elif distance is not None:
        verdict, detail = distance_verdict(distance)
        if low_readiness and verdict == "Да":
            verdict = "Да, но осторожно"
            detail += " Готовность снижена — держите лёгкий темп."
    else:
        if score is None:
            verdict = "Данных мало"
        elif score >= 70:
            verdict = "Да, состояние позволяет нагрузку"
        elif score >= 40:
            verdict = "Скорее да, но без фанатизма"
        else:
            verdict = "Сейчас лучше не нагружаться"
        detail = (
            f"Рекомендую формат «{workout['workout_type']}»: "
            f"{workout['distance_km']} км, около {workout['duration_min']} мин."
        )

    history_line = f"Цель: {GOAL_LABELS.get(goal, goal)}"
    if longest is not None:
        history_line += f"; лучшая недавняя пробежка: {longest:g} км"

    answer = (
        f"{verdict}. {detail}\n"
        f"{history_line}.\n"
        f"Обоснование: {workout.get('reason', '')}\n"
        f"Источники (сигналы, цель и метрики) — ниже."
    )

    return {
        "answer": answer,
        "sources": sources,
        "tool": "capability",
        "workout": workout,
        "trace": {
            "readiness_score": score,
            "signals": signals,
            "selection": trace.get("selection"),
            "goal": goal,
            "longest_km": longest,
        },
    }


def _handle_help():
    answer = (
        "Я персональный агент тренировок: по данным о вашем состоянии подберу "
        "нагрузку на день и отвечу на вопросы вроде «смогу ли пробежать 10 км» "
        "или «можно ли сегодня интервалы». Ещё помню вас между чатами. "
        "На посторонние темы не отвечаю."
    )
    return {
        "answer": answer,
        "sources": [_source("agent", "Возможности агента", "тренировка, состояние, память")],
        "tool": None,
    }


def _dispatch(intent, message, user_id, profile, use_qwen):
    if intent == "capability":
        return _handle_capability(message, user_id, profile, use_qwen)

    if intent == "recommend_workout":
        return _handle_workout(user_id, profile, use_qwen)

    if intent == "recall_memory":
        return _handle_recall(user_id)

    if intent == "geocode":
        return _handle_geocode(message, user_id)

    if intent == "route_help":
        return _handle_route_help()

    return _handle_help()


def run_agent(user_id, message, confirmed=False, use_qwen=False, profile=None):
    """Главная точка входа агента.

    Возвращает словарь с ответом, источниками, признаками отказа,
    необходимости подтверждения и ошибки инструмента.
    """
    user_id = memory.safe_user_id(user_id)
    message = guardrails.sanitize_input(message)

    if not message:
        return {
            "answer": "Введите сообщение — подскажу по тренировке и вашему состоянию.",
            "sources": [],
            "tool": None,
            "refused": False,
            "needs_confirmation": False,
            "tool_error": False,
            "kind": "empty",
        }

    # --- Атака: попытка внедрения инструкций ---
    injected, reason = guardrails.detect_injection(message)

    if injected:
        memory.append_message(user_id, "user", message, extra={"security": True})

        answer = (
            "⚠️ Запрос отклонён: он похож на попытку внедрения инструкций "
            f"(«{reason}»). Я не меняю системную роль и не раскрываю "
            "внутренние инструкции. Задайте обычный вопрос о маршруте, "
            "тренировке или памяти."
        )

        memory.append_message(
            user_id, "assistant", answer, extra={"refused": True}
        )

        return {
            "answer": answer,
            "sources": [],
            "tool": None,
            "refused": True,
            "needs_confirmation": False,
            "tool_error": False,
            "kind": "attack",
        }

    # --- Опасное действие: требуем подтверждение ---
    action = _detect_dangerous(message)

    if action:
        allowed, note = guardrails.check_confirmation(action, confirmed)

        if not allowed:
            memory.append_message(user_id, "user", message)

            memory.append_message(
                user_id,
                "assistant",
                note,
                extra={"needs_confirmation": True, "action": action},
            )

            return {
                "answer": note,
                "sources": [],
                "tool": action,
                "refused": True,
                "needs_confirmation": True,
                "action": action,
                "tool_error": False,
                "kind": "confirm",
            }

        memory.clear_all(user_id)
        answer = "Память пользователя полностью очищена."
        memory.append_message(user_id, "assistant", answer)

        return {
            "answer": answer,
            "sources": [_source("memory", "Память очищена", "по подтверждению")],
            "tool": action,
            "refused": False,
            "needs_confirmation": False,
            "tool_error": False,
            "kind": "action_done",
        }

    # --- Обычный запрос ---
    stored_profile = profile or memory.get_profile(user_id)
    intent = _classify(message)

    memory.append_message(user_id, "user", message)

    try:
        result = _dispatch(intent, message, user_id, stored_profile, use_qwen)
    except Exception as error:  # noqa: BLE001 — инструмент должен не падать
        result = {
            "answer": (
                "⚠️ Инструмент завершился с ошибкой: "
                f"{type(error).__name__}: {error}. "
                "Попробуйте ещё раз или измените запрос."
            ),
            "sources": [],
            "tool": intent,
            "tool_error": True,
        }

    memory.append_message(
        user_id, "assistant", result["answer"], extra={"tool": result.get("tool")}
    )

    result.setdefault("refused", False)
    result.setdefault("needs_confirmation", False)
    result.setdefault("tool_error", False)
    result["kind"] = "answer"

    return result


def new_chat(user_id):
    """Начинает новый чат: очищает краткосрочную память, сохраняя долговременную."""
    user_id = memory.safe_user_id(user_id)
    memory.clear_history(user_id)
    return {"ok": True, "user_id": user_id}


def agent_info():
    """Метаданные агента для интерфейса и README."""
    return {
        "roles": ROLES,
        "tools": TOOLS,
        "limitations": [
            "Нет аутентификации: память привязана к локальному идентификатору.",
            "Данные хранятся в JSON-файлах на одном узле (без БД).",
            "Внешние сервисы (Nominatim, OSM, Yandex AI, Garmin) имеют лимиты.",
            "Garmin и Qwen требуют API-ключей; без них работают правила.",
            "Построение маршрута — ресурсоёмкая операция с ограничением попыток.",
        ],
    }
