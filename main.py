
import os
import uuid
import math

import requests

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

from route_ai.contour import extract_control_points
from route_ai.optimizer import optimize_route
from route_ai.osm_router import SHAPE_HALF_SIZE_M


load_dotenv()

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

YANDEX_MAPS_API_KEY = os.getenv("YANDEX_MAPS_API_KEY")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def parse_coordinates(data):
    try:
        lat = float(data.get("lat"))
        lon = float(data.get("lon"))
    except (TypeError, ValueError):
        raise ValueError(
            "Сначала выбери место на карте или введи адрес"
        )

    if not math.isfinite(lat) or not math.isfinite(lon):
        raise ValueError("Некорректные координаты")

    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("Координаты находятся вне допустимого диапазона")

    return lat, lon


@app.route("/")
def index():
    return render_template(
        "index.html",

        # Важно: имя совпадает с переменной в HTML
        YANDEX_MAPS_API_KEY=YANDEX_MAPS_API_KEY
    )


@app.route("/geocode", methods=["POST"])
def geocode():
    address = request.form.get("address", "").strip()

    if not address:
        return jsonify({
            "error": "Введите город или адрес"
        }), 400

    url = "https://nominatim.openstreetmap.org/search"

    headers = {
        "User-Agent": "RouteAI-Educational-Project/1.0"
    }

    params = {
        "q": address,
        "format": "jsonv2",
        "limit": 1
    }

    try:
        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=(5, 30)
        )

        response.raise_for_status()
        data = response.json()

        if not data:
            return jsonify({
                "error": "Город или адрес не найден"
            }), 404

        return jsonify({
            "lat": float(data[0]["lat"]),
            "lon": float(data[0]["lon"]),
            "display_name": data[0]["display_name"]
        })

    except requests.exceptions.Timeout:
        app.logger.warning("Nominatim timeout")

        return jsonify({
            "error": (
                "Сервис поиска адресов не отвечает. "
                "Попробуйте позже или выберите место на карте."
            )
        }), 503

    except requests.exceptions.RequestException:
        app.logger.exception("Ошибка геокодирования")

        return jsonify({
            "error": "Не удалось связаться с сервисом поиска адресов"
        }), 502

    except (ValueError, KeyError, TypeError):
        app.logger.exception("Некорректный ответ геокодера")

        return jsonify({
            "error": "Сервис вернул некорректные данные"
        }), 502


@app.route("/upload", methods=["POST"])
def upload():

    if "image" not in request.files:
        return jsonify({
            "error": "Изображение не выбрано"
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "Выбери файл"
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": "Поддерживаются PNG, JPG и BMP"
        }), 400

    try:
        center_lat, center_lon = parse_coordinates(request.form)

    except ValueError as error:
        return jsonify({
            "error": str(error)
        }), 400

    safe_name = secure_filename(file.filename)

    if "." not in safe_name:
        return jsonify({
            "error": "Некорректное имя файла"
        }), 400

    extension = safe_name.rsplit(".", 1)[1].lower()

    filename = f"{uuid.uuid4().hex}.{extension}"

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    file.save(filepath)

    try:
        print("\n========== НОВЫЙ ЗАПРОС ==========")
        print(f"Выбранное место: {center_lat}, {center_lon}")

        # 1. Извлекаем контрольные точки изображения
        points = extract_control_points(filepath)

        # 2. Оптимизируем маршрут
        result = optimize_route(
            points,
            center_lat=center_lat,
            center_lon=center_lon
        )

        return jsonify({
            "points": result.get("points", points),
            "optimized_points": result["points"],
            "route": result["route"],
            "score": result["score"],

            "center": {
                "lat": center_lat,
                "lon": center_lon
            },

            "size_m": SHAPE_HALF_SIZE_M,

            "message": (
                f"Контур: {len(points)} точек. "
                f"Маршрут: {len(result['route'])} точек. "
                f"Оптимизация завершена."
            )
        })

    except ValueError as error:
        return jsonify({
            "error": str(error)
        }), 400

    except Exception:
        app.logger.exception(
            "Ошибка обработки изображения"
        )

        return jsonify({
            "error": (
                "Не удалось обработать изображение "
                "или построить маршрут"
            )
        }), 500

    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == "__main__":
    app.run(debug=True)
