from datetime import date, timedelta
from math import isfinite
from statistics import median


WORKOUT_TYPES = ("recovery", "easy", "long", "tempo", "interval")
CHECK_INS = ("okay", "tired", "sore_legs", "wants_easy", "rest_requested")
GOALS = ("general_fitness", "5k", "10k", "half_marathon", "marathon")

SIGNALS = {
    "poor_sleep": "сон короче 6 часов",
    "low_hrv": "HRV ниже личного базового уровня",
    "high_resting_hr": "пульс в покое выше личного базового уровня",
    "hard_workout_yesterday": "вчера была тяжёлая тренировка",
    "hard_workout_today": "сегодня уже была тяжёлая тренировка",
    "high_weekly_load": "объём за 7 дней выше привычного",
    "training_streak": "нагрузка несколько дней подряд",
    "low_source_readiness": "источник сообщил о низкой готовности",
    "tired": "пользователь отметил усталость",
    "sore_legs": "пользователь отметил, что болят ноги",
    "wants_easy": "пользователь хочет лёгкую нагрузку",
    "rest_requested": "пользователь выбрал отдых",
    "incomplete_data": "не хватает данных для оценки готовности",
}


def number(value, field, minimum=0, maximum=float("inf")):
    if (
        type(value) not in (int, float)
        or not minimum <= value <= maximum
        or not isfinite(value)
    ):
        raise ValueError(f"Некорректное числовое поле: {field}")
    return value


def optional_number(data, field, minimum=0, maximum=float("inf")):
    value = data.get(field)
    return None if value is None else number(value, field, minimum, maximum)


def object_value(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field}: ожидается JSON-объект")
    return value


def choice(value, field, options):
    if value not in options:
        allowed = ", ".join("null" if option is None else option for option in options)
        raise ValueError(f"{field}: допустимые значения — {allowed}")
    return value


def get_features(profile):
    as_of = date.fromisoformat(profile["as_of"])
    start = profile.get("activity_history_start")
    start = date.fromisoformat(start) if start is not None else None
    if start is not None and start > as_of:
        raise ValueError("activity_history_start позже as_of")

    activities = {}
    workout_log = profile.get("workouts")
    if workout_log is None and start is None:
        workout_log = []
    if not isinstance(workout_log, list):
        raise ValueError("workouts: ожидается список")
    for workout in workout_log:
        workout = object_value(workout, "workout")
        day = date.fromisoformat(workout["date"])
        if day > as_of or (start is not None and day < start):
            raise ValueError("Дата тренировки за пределами журнала")
        km = number(workout["running_km"], "workout.running_km", maximum=1000)
        intensity = choice(
            workout["intensity"], "workout.intensity", ("easy", "moderate", "hard", "unknown")
        )
        activities.setdefault(day, []).append((km, intensity))

    def hard_on(day):
        intensities = {intensity for _, intensity in activities.get(day, ())}
        if "hard" in intensities:
            return True
        if "unknown" in intensities:
            return None
        return False if start is not None and start <= day else None

    def weekly_km(end):
        first = end - timedelta(days=6)
        if start is None or start > first:
            return None
        return sum(
            km for day, workouts in activities.items() if first <= day <= end
            for km, _ in workouts
        )

    yesterday = as_of - timedelta(days=1)
    streak = 0
    day = as_of if as_of in activities else yesterday
    while day in activities:
        streak += 1
        day -= timedelta(days=1)
    # A partial history can establish a minimum streak, but cannot establish zero.
    streak = streak if streak or (start is not None and start <= yesterday) else None

    current_week, *previous_weeks = [weekly_km(as_of - timedelta(weeks=i)) for i in range(5)]
    baseline_km = median(previous_weeks) if None not in previous_weeks else None

    sleep = optional_number(profile, "sleep_hours", maximum=24)
    rhr = optional_number(profile, "resting_hr", 1, 300)
    baseline_rhr = optional_number(profile, "baseline_resting_hr", 1, 300)
    hrv = optional_number(profile, "hrv", 0.01, 1000)
    baseline_hrv = optional_number(profile, "baseline_hrv", 0.01, 1000)
    return {
        "sleep_hours": sleep,
        "resting_hr_change": None if None in (rhr, baseline_rhr) else rhr - baseline_rhr,
        "hrv_change_pct": (
            None if None in (hrv, baseline_hrv) else (hrv - baseline_hrv) / baseline_hrv * 100
        ),
        "vo2max": optional_number(profile, "vo2max", 1, 150),
        "last_workout_date": max(activities).isoformat() if activities else None,
        "hard_workout_yesterday": hard_on(yesterday),
        "hard_workout_today": hard_on(as_of),
        "consecutive_training_days": streak,
        "weekly_running_km": current_week,
        "baseline_weekly_km": baseline_km,
        "weekly_load_ratio": (
            current_week / baseline_km if current_week is not None and baseline_km else None
        ),
        "source_readiness": choice(
            profile.get("source_readiness"), "source_readiness", (None, "low", "medium", "high")
        ),
    }


def build_options(profile, features):
    sleep = features["sleep_hours"]
    hrv = features["hrv_change_pct"]
    rhr = features["resting_hr_change"]
    streak = features["consecutive_training_days"]
    ratio = features["weekly_load_ratio"]
    hard_yesterday = features["hard_workout_yesterday"]
    hard_today = features["hard_workout_today"]
    rules = (
        (sleep is not None and sleep < 6, "poor_sleep", 25),
        (hrv is not None and hrv < -15, "low_hrv", 20),
        (rhr is not None and rhr > 8, "high_resting_hr", 15),
        (hard_yesterday, "hard_workout_yesterday", 20),
        (hard_today, "hard_workout_today", 20),
        (ratio is not None and ratio > 1.2, "high_weekly_load", 10),
        (streak is not None and streak >= 3, "training_streak", 10),
        (features["source_readiness"] == "low", "low_source_readiness", 10),
    )
    penalties = {signal: penalty for applies, signal, penalty in rules if applies}
    score = max(0, 100 - sum(penalties.values()))
    signals = list(penalties)

    check_in = choice(profile.get("check_in", "okay"), "check_in", CHECK_INS)
    if check_in != "okay":
        signals.append(check_in)

    incomplete = None in (sleep, hrv, rhr, ratio, streak, hard_yesterday, hard_today)
    if incomplete:
        signals.append("incomplete_data")

    permitted = WORKOUT_TYPES
    if score < 40 or check_in in ("sore_legs", "rest_requested") or hard_today:
        permitted = ()
    elif score < 60 or check_in == "tired":
        permitted = ("recovery",)
    elif signals:
        permitted = ("recovery", "easy")

    available = number(profile["available_time_min"], "available_time_min", maximum=1440)
    templates = object_value(profile.get("workout_templates", {}), "workout_templates")
    options = {"rest": {"distance_km": 0, "duration_min": 0, "target_hr": None}}
    for kind, template in templates.items():
        choice(kind, "workout_type", WORKOUT_TYPES)
        template = object_value(template, kind)
        distance = number(template["distance_km"], f"{kind}.distance_km", 0.01, 1000)
        duration = template["duration_min"]
        if type(duration) is not int:
            raise ValueError(f"{kind}.duration_min: ожидается целое число")
        number(duration, f"{kind}.duration_min", 1, 1440)
        target_hr = template.get("target_hr")
        if target_hr is not None:
            if not isinstance(target_hr, list) or len(target_hr) != 2:
                raise ValueError(f"{kind}.target_hr: ожидается [нижний, верхний]")
            lower = number(target_hr[0], f"{kind}.target_hr[0]", 1, 300)
            upper = number(target_hr[1], f"{kind}.target_hr[1]", lower, 300)
            target_hr = f"{lower:g}-{upper:g}"
        if kind in permitted and duration <= available:
            options[kind] = {
                "distance_km": distance,
                "duration_min": duration,
                "target_hr": target_hr,
            }
    return None if incomplete else score, signals, options


def recommend(profile, select_type=None):
    """Return the workout and a local trace. The selector sees only derived data."""
    profile = object_value(profile, "profile")
    features = get_features(profile)
    score, signals, options = build_options(profile, features)
    goal = choice(profile.get("user_goal", "general_fitness"), "user_goal", GOALS)
    selected = "recovery" if "recovery" in options else "rest"
    evidence = []
    if score is None:
        sleep_hours = features["sleep_hours"]
        rhr = features["resting_hr_change"]
        hrv = features["hrv_change_pct"]
        sleep_ok = sleep_hours is not None and sleep_hours >= 6
        recovery_ok = (rhr is not None and rhr <= 0) or (hrv is not None and hrv >= -15)
        recent_load_ok = (
            features["hard_workout_today"] is False and features["hard_workout_yesterday"] is False
        )
        if sleep_ok:
            evidence.append("сон не короче 6 часов")
        if rhr is not None and rhr <= 0:
            evidence.append("пульс в покое не выше обычного")
        if hrv is not None and hrv >= -15:
            evidence.append("HRV не снизился больше чем на 15%")
        if recent_load_ok:
            evidence.append("в журнале нет тяжёлых тренировок за сегодня и вчера")
        if (
            "easy" in options and sleep_ok and recovery_ok and recent_load_ok
            and set(signals) <= {"incomplete_data", "wants_easy"}
        ):
            selected = "easy"
    selection = "rules"
    if select_type is not None and len(options) > 1:
        sleep = None
        if features["sleep_hours"] is not None:
            sleep = "poor" if features["sleep_hours"] < 6 else "adequate"
        context = {
            "readiness_score": score,
            "sleep": sleep,
            "recovery": features["source_readiness"],
            "hard_workout_yesterday": features["hard_workout_yesterday"],
            "weekly_load_ratio": features["weekly_load_ratio"],
            "signals": signals,
            "available_evidence": evidence,
            "user_goal": goal,
            "allowed_workouts": {
                kind: {"distance_km": plan["distance_km"], "duration_min": plan["duration_min"]}
                for kind, plan in options.items()
            },
        }
        try:
            candidate = select_type(context)
        except RuntimeError as error:
            selection = f"fallback: {error}"
        else:
            if isinstance(candidate, str) and candidate in options:
                selected = candidate
                selection = "qwen"
            else:
                selection = "fallback: недопустимый тип тренировки"

    reasons = evidence.copy() if selected == "easy" else []
    reasons.extend(SIGNALS[signal] for signal in signals)
    if selected == "rest" and len(options) == 1 and not reasons:
        reasons.append("в доступное время нет подходящего шаблона пробежки")
    elif not reasons:
        reasons.append("выбран допустимый вариант с учётом цели и доступного времени")

    workout = {"workout_type": selected, **options[selected], "reason": ", ".join(reasons)}
    trace = {
        "readiness_score": score,
        "features": features,
        "signals": signals,
        "allowed_types": list(options),
        "selection": selection,
    }
    return workout, trace
