"""Read personal Garmin Connect data into the training agent profile."""

import os
from datetime import date, timedelta
from statistics import median

from .core import object_value


def metric(value, minimum, maximum):
    if type(value) in (int, float) and minimum <= value <= maximum:
        return value
    return None


def rows(payload, name):
    if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
        raise RuntimeError(f"неожиданный ответ Garmin для {name}")
    return payload


def readings(payload, as_of, field, minimum, maximum):
    first = (as_of - timedelta(days=28)).isoformat()
    last = as_of.isoformat()
    result = {}
    for row in payload:
        day = row.get("calendarDate")
        value = metric(row.get(field), minimum, maximum)
        if isinstance(day, str) and first <= day <= last and value is not None:
            result[day] = value
    return result


def baseline(values, today):
    past = [value for day, value in values.items() if day < today]
    return median(past) if len(past) >= 7 else None


def resting_readings(payload, as_of):
    if isinstance(payload, dict):
        payload = payload.get("data")
    daily = []
    for row in rows(payload, "пульса"):
        heart_rate = row.get("heartRate")
        value = row.get("restingHeartRate")
        if isinstance(heart_rate, dict):
            value = heart_rate.get("restingValue", value)
        daily.append({"calendarDate": row.get("calendarDate"), "restingHeartRate": value})
    return readings(daily, as_of, "restingHeartRate", 1, 300)


def activity_log(client, start_day, as_of):
    page_size = 100
    workouts = []
    seen = set()
    for offset in range(0, 1000, page_size):
        page = rows(
            client.search_activities(
                start=offset, limit=page_size, start_date=start_day, end_date=as_of
            ),
            "журнала тренировок",
        )
        for item in page:
            activity_id = item.get("activityId")
            if type(activity_id) is not int or activity_id in seen:
                raise RuntimeError("Garmin вернул неполный или повторяющийся журнал тренировок")
            seen.add(activity_id)
            if item.get("isParent") is True:
                continue
            activity_type = item.get("activityType") or {}
            try:
                day = date.fromisoformat(item["startTimeLocal"][:10])
                kind = activity_type["typeKey"]
            except (KeyError, TypeError, ValueError) as error:
                raise RuntimeError("в журнале Garmin отсутствует дата или вид тренировки") from error
            if not isinstance(kind, str):
                raise RuntimeError("в журнале Garmin указан неизвестный вид тренировки")
            if not start_day <= day <= as_of:
                continue
            running = kind in {"running", "ultra_run"} or kind.endswith("_running")
            meters = metric(item.get("distance"), 0, 1_000_000) if running else 0
            if meters is None:
                raise RuntimeError("в журнале Garmin отсутствует дистанция пробежки")
            effects = [
                score for field in ("aerobicTrainingEffect", "anaerobicTrainingEffect")
                if (score := metric(item.get(field), 0, 5)) is not None
            ]
            effect = max(effects, default=None)
            if effect is None:
                intensity = "unknown"
            elif effect >= 4:
                intensity = "hard"
            elif effect >= 2:
                intensity = "moderate"
            else:
                intensity = "easy"
            workouts.append({"date": day.isoformat(), "running_km": meters / 1000, "intensity": intensity})
        if len(page) < page_size:
            return workouts
    raise RuntimeError("достигнут предел получения тренировок Garmin за выбранный период")


def build_profile(client, preferences, as_of, optional):
    today = as_of.isoformat()
    first = as_of - timedelta(days=28)
    start_day = as_of - timedelta(days=34)

    sleep = optional(client.get_daily_sleep, as_of) or {}
    sleep = sleep.get("dailySleepDTO", sleep) or {}
    sleep_seconds = metric(sleep.get("sleepTimeSeconds"), 1, 86400)
    heart = optional(client.get_daily_summaries, first, as_of) or []
    hrv = optional(client.get_daily_hrv_summaries, first, as_of) or {}
    vo2max = optional(client.get_daily_vo2_max, first, as_of, sport="RUNNING") or []
    resting = resting_readings(heart, as_of)
    hrv_values = readings(
        rows(hrv.get("hrvSummaries") or [], "HRV"), as_of, "lastNightAvg", 0.01, 1000
    )
    running_vo2max = readings(
        [row.get("generic") or {} for row in rows(vo2max, "VO₂max")],
        as_of, "vo2MaxValue", 1, 150,
    )

    profile = {
        key: preferences[key]
        for key in ("available_time_min", "user_goal", "check_in", "workout_templates")
        if key in preferences
    }
    return {
        **profile,
        "as_of": today,
        "activity_history_start": start_day.isoformat(),
        "workouts": activity_log(client, start_day, as_of),
        "sleep_hours": sleep_seconds / 3600 if sleep_seconds is not None else None,
        "resting_hr": resting.get(today),
        "baseline_resting_hr": baseline(resting, today),
        "hrv": hrv_values.get(today),
        "baseline_hrv": baseline(hrv_values, today),
        "vo2max": running_vo2max.get(max(running_vo2max, default=None)),
    }


def load_profile(preferences, as_of):
    preferences = object_value(preferences, "profile")
    try:
        from dotenv import load_dotenv
        from garmin_personal_api import GarminPersonalApiClient, PersonalApiAuthenticator
        from garmin_personal_api.errors import GarminPersonalApiError, HttpError
        from requests import RequestException, Session
        from requests.adapters import HTTPAdapter
        from urllib3.util import Retry
    except ImportError as error:
        raise RuntimeError("для Garmin установите requirements.txt в Python 3.12+") from error

    load_dotenv()
    key = os.getenv("GARMIN_PERSONAL_API_KEY", "").strip()
    if not key:
        raise RuntimeError("задайте GARMIN_PERSONAL_API_KEY в локальном файле .env")

    def optional(method, *args, **kwargs):
        try:
            return method(*args, **kwargs)
        except HttpError as error:
            if error.status_code not in (403, 404):
                raise
            return None

    try:
        with Session() as session:
            session.mount("https://personal.connectapi.garmin.com/", HTTPAdapter(max_retries=Retry(
                total=1, connect=0, read=0, status=1,
                allowed_methods={"GET", "POST"}, status_forcelist={504},
                raise_on_status=False, respect_retry_after_header=False,
            )))
            with PersonalApiAuthenticator(session=session, timeout=15) as authenticator:
                token = authenticator.obtain_token(key)
                with GarminPersonalApiClient(token.access_token, session=session, timeout=15) as client:
                    return build_profile(client, preferences, as_of, optional)
    except HttpError as error:
        raise RuntimeError(f"Garmin Connect вернул HTTP {error.status_code}") from error
    except (GarminPersonalApiError, RequestException, OSError) as error:
        raise RuntimeError(f"ошибка соединения с Garmin Connect ({type(error).__name__})") from error
