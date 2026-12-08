
import os
import time
import uuid
import threading
import requests

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from route_ai.contour import extract_control_points
from route_ai.optimizer import optimize_route
from route_ai.osm_router import SHAPE_HALF_SIZE_M


load_dotenv()

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

GEOCODE_CACHE = {}
GEOCODE_LOCK = threading.Lock()
LAST_GEOCODE_REQUEST = 0.0

GEOCODE_URL = "https://nominatim.openstreetmap.org/search"

GEOCODE_HEADERS = {
    "User-Agent": "RouteAI-EducationalProject/1.0"
}

GEOCODE_TIMEOUT = (5, 15)


def normalize_address(address):
    return " ".join(address.casefold().split())


def geocode_address(address):
    global LAST_GEOCODE_REQUEST

    cache_key = normalize_address(address)

    with GEOCODE_LOCK:
        cached = GEOCODE_CACHE.get(cache_key)

    if cached:
        print("[GEOCODE] Результат взят из кэша.")
        return cached

    params = {
        "q": address,
        "format": "jsonv2",
        "limit": 1,
        "accept-language": "ru"
    }

    for attempt in range(3):
        try:
            with GEOCODE_LOCK:
                elapsed = time.monotonic() - LAST_GEOCODE_REQUEST
                wait_time = max(0.0, 1.1 - elapsed)

                if wait_time > 0:
                    time.sleep(wait_time)

                LAST_GEOCODE_REQUEST = time.monotonic()

            print(
                f"[GEOCODE] Запрос: {address} "
                f"| попытка {attempt + 1}/3"
            )

            response = requests.get(
                GEOCODE_URL,
                params=params,
                headers=GEOCODE_HEADERS,
                timeout=GEOCODE_TIMEOUT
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
                "display_name": place["display_name"]
            }

            with GEOCODE_LOCK:
                GEOCODE_CACHE[cache_key] = result

            return result

        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError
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


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def parse_coordinates(value):
    try:
        coordinate = float(value)
    except (TypeError, ValueError):
        raise ValueError("Некорректные координаты.")

    return coordinate


@app.route("/")
def index():
    return render_template(
        "index.html",
        yandex_maps_api_key=os.getenv("YANDEX_MAPS_API_KEY")
    )


@app.route("/geocode", methods=["POST"])
def geocode():
    address = request.form.get("address", "").strip()

    if not address:
        return jsonify({
            "error": "Введите адрес или название места."
        }), 400

    try:
        result = geocode_address(address)

        if result is None:
            return jsonify({
                "error": "Место не найдено. Проверьте адрес."
            }), 404

        return jsonify(result)

    except RuntimeError as error:
        return jsonify({"error": str(error)}), 503


@app.route("/upload", methods=["POST"])
def upload():
    filepath = None

    try:
        if "image" not in request.files:
            return jsonify({
                "error": "Изображение не было передано."
            }), 400

        file = request.files["image"]

        if file.filename == "":
            return jsonify({
                "error": "Выберите изображение."
            }), 400

        if not allowed_file(file.filename):
            return jsonify({
                "error": "Поддерживаются только PNG, JPG, JPEG и BMP."
            }), 400

        lat = parse_coordinates(request.form.get("lat"))
        lon = parse_coordinates(request.form.get("lon"))

        if not -90 <= lat <= 90:
            raise ValueError("Некорректная широта.")

        if not -180 <= lon <= 180:
            raise ValueError("Некорректная долгота.")

        try:
            target_length_km = float(
                request.form.get("target_length_km", "4")
            )
        except (TypeError, ValueError):
            raise ValueError("Укажи корректную длину маршрута.")

        if not 1 <= target_length_km <= 100:
            raise ValueError(
                "Длина маршрута должна быть от 1 до 100 км."
            )

        extension = secure_filename(file.filename).rsplit(".", 1)[1].lower()
        filename = f"{uuid.uuid4().hex}.{extension}"

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        file.save(filepath)

        print("[UPLOAD] Извлечение контура...")
        points = extract_control_points(filepath)

        print(
            f"[UPLOAD] Запуск оптимизации. "
            f"Целевая длина: {target_length_km} км"
        )

        result = optimize_route(
            points,
            center_lat=lat,
            center_lon=lon,
            target_length_km=target_length_km
        )

        actual_length_km = result.get("actual_length_km")

        return jsonify({
            "points": result.get("points", points),
            "optimized_points": result["points"],
            "route": result["route"],
            "score": result["score"],

            "center": {
                "lat": lat,
                "lon": lon
            },

            "size_m": result.get("size_m", SHAPE_HALF_SIZE_M),
            "message": "Оптимизация завершена.",

            "target_length_km": target_length_km,
            "actual_length_km": actual_length_km,

            "ai_used": result.get("ai_used", False),
            "ai_log": result.get("ai_log", []),
            "improvement_percent": result.get(
                "improvement_percent", 0
            ),

            "timing": result.get("timing", {})
        })

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    except Exception as error:
        print(f"[UPLOAD] Ошибка построения маршрута: {error}")

        return jsonify({
            "error": "Внутренняя ошибка при построении маршрута.",
            "details": str(error)
        }), 500

    finally:
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except OSError as error:
                print("[UPLOAD] Не удалось удалить файл:", error)


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
