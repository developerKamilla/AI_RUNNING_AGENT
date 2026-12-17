"""Геокодирование адресов через Nominatim (OpenStreetMap).

Модуль вынесен из ``main.py``, чтобы им могли пользоваться и Flask-приложение,
и агент-ассистент (инструмент ``geocode``). Логика полностью сохраняет
прежнее поведение: кэш, ограничение частоты запросов и повторы при ошибках.
"""

import threading
import time

import requests

GEOCODE_URL = "https://nominatim.openstreetmap.org/search"

GEOCODE_HEADERS = {
    "User-Agent": "RouteAI-EducationalProject/1.0"
}

GEOCODE_TIMEOUT = (5, 15)

_CACHE = {}
_LOCK = threading.Lock()
_LAST_REQUEST = 0.0


def normalize_address(address):
    return " ".join(str(address).casefold().split())


def geocode_address(address):
    """Возвращает ``{"lat", "lon", "display_name"}`` или ``None``.

    Бросает ``RuntimeError`` при недоступности сервиса.
    """
    global _LAST_REQUEST

    cache_key = normalize_address(address)

    with _LOCK:
        cached = _CACHE.get(cache_key)

    if cached:
        print("[GEOCODE] Результат взят из кэша.")
        return cached

    params = {
        "q": address,
        "format": "jsonv2",
        "limit": 1,
        "accept-language": "ru",
    }

    for attempt in range(3):
        try:
            with _LOCK:
                elapsed = time.monotonic() - _LAST_REQUEST
                wait_time = max(0.0, 1.1 - elapsed)

                if wait_time > 0:
                    time.sleep(wait_time)

                _LAST_REQUEST = time.monotonic()

            print(
                f"[GEOCODE] Запрос: {address} "
                f"| попытка {attempt + 1}/3"
            )

            response = requests.get(
                GEOCODE_URL,
                params=params,
                headers=GEOCODE_HEADERS,
                timeout=GEOCODE_TIMEOUT,
            )

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")

                try:
                    wait_time = min(float(retry_after), 30)
                except (TypeError, ValueError):
                    wait_time = 5

                if attempt < 2:
                    time.sleep(wait_time)
                    continue

                raise RuntimeError("Nominatim ограничил запросы.")

            response.raise_for_status()
            results = response.json()

            if not results:
                return None

            place = results[0]

            result = {
                "lat": float(place["lat"]),
                "lon": float(place["lon"]),
                "display_name": place["display_name"],
            }

            with _LOCK:
                _CACHE[cache_key] = result

            return result

        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
        ) as error:
            print("[GEOCODE] Временная ошибка:", error)

            if attempt < 2:
                time.sleep(2 * (attempt + 1))

        except requests.exceptions.HTTPError as error:
            raise RuntimeError(
                "Сервис поиска адресов вернул HTTP-ошибку."
            ) from error

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                "Не удалось связаться с сервисом поиска адресов."
            ) from error

        except (ValueError, KeyError, TypeError) as error:
            raise RuntimeError(
                "Сервис поиска адресов вернул некорректный ответ."
            ) from error

    raise RuntimeError(
        "Сервис поиска адресов не отвечает. Попробуйте позже."
    )
