
import os
import uuid
import logging
from datetime import date

from flask import (
    Flask, render_template, request, jsonify, session
)
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from route_ai.contour import extract_control_points, text_route_points
from route_ai.optimizer import optimize_route
from route_ai.territory import build_checked_route
from route_ai.osm_router import SHAPE_HALF_SIZE_M
from route_ai.geocode import geocode_address
from route_ai import agent as agent_module
from route_ai import memory as memory_module


load_dotenv()

app = Flask(__name__)

secret_key = os.getenv("FLASK_SECRET_KEY")
if not secret_key:
    raise RuntimeError(
        "Добавьте FLASK_SECRET_KEY в .env. "
        "Сгенерируйте случайный ключ перед запуском."
    )

app.config.update(
    SECRET_KEY=secret_key,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False,  # Для локального HTTP.
    MAX_CONTENT_LENGTH=10 * 1024 * 1024,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("route_ai")

app.config["UPLOAD_FOLDER"] = "uploads"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

DEFAULT_TEMPLATES = {
    "recovery": {"distance_km": 4, "duration_min": 30},
    "easy": {"distance_km": 6, "duration_min": 40, "target_hr": [135, 150]},
    "long": {"distance_km": 10, "duration_min": 70},
    "tempo": {"distance_km": 7, "duration_min": 45},
    "interval": {"distance_km": 6, "duration_min": 45},
}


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


def build_profile(payload):
    profile = dict(payload or {})

    profile.setdefault("as_of", date.today().isoformat())
    profile.setdefault("user_goal", "general_fitness")
    profile.setdefault("check_in", "okay")
    profile.setdefault("available_time_min", 45)
    profile.setdefault("workout_templates", DEFAULT_TEMPLATES)
    profile.setdefault("activity_history_start", None)

    return profile


def _error_response(operation, error, status=500):
    """Записывает подробности ошибки в журнал, но не раскрывает их клиенту."""
    logger.exception("%s завершилась ошибкой: %s", operation, type(error).__name__)
    return jsonify({
        "error": "Операция не выполнена. Попробуйте ещё раз."
    }), status


@app.route("/app")
def index():
    return render_template(
        "index.html",
        yandex_maps_api_key=os.getenv("YANDEX_MAPS_API_KEY")
    )


@app.route("/landing")
@app.route("/")
def landing():
    return render_template("landing.html")


@app.route("/preview")
def preview():
    return render_template(
        "_preview.html",
        yandex_maps_api_key=os.getenv("YANDEX_MAPS_API_KEY")
    )


@app.route("/geocode", methods=["POST"])
def geocode():
    address = request.form.get("address", "").strip()

    if not address:
        return jsonify({"error": "Введите адрес или название места."}), 400

    try:
        result = geocode_address(address)

        if result is None:
            return jsonify({"error": "Место не найдено. Проверьте адрес."}), 404

        return jsonify(result)

    except RuntimeError:
        return jsonify({"error": "Сервис поиска места временно недоступен."}), 503

    except Exception as error:
        return _error_response("GEOCODE", error)


@app.route("/upload", methods=["POST"])
def upload():
    filepath = None

    try:
        prompt = request.form.get("route_prompt", "").strip()
        file = request.files.get("image")

        if len(prompt) > 300:
            raise ValueError("Сократите запрос до 300 символов.")

        if not prompt and (not file or not allowed_file(file.filename)):
            raise ValueError(
                "Загрузите PNG, JPG, JPEG или BMP либо опишите маршрут."
            )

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
            raise ValueError("Длина маршрута должна быть от 1 до 100 км.")

        length_range = None

        if prompt:
            points, length_range = text_route_points(prompt)
            target_length_km = sum(length_range) / 2
        else:
            extension = secure_filename(file.filename).rsplit(".", 1)[1].lower()
            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                f"{uuid.uuid4().hex}.{extension}"
            )
            file.save(filepath)
            points = extract_control_points(filepath)

        logger.info(
            "UPLOAD: запуск оптимизации, целевая длина %.2f км",
            target_length_km,
        )

        departure = request.form.get("departure")
        access = None

        if departure:
            result, access = build_checked_route(
                points,
                lat,
                lon,
                target_length_km,
                length_range,
                departure,
                int(request.form.get("duration", "60")),
            )

            if result is None:
                return jsonify(
                    error="Подходящий обход не найден.",
                    access=access,
                ), 422
        else:
            result = optimize_route(
                points,
                center_lat=lat,
                center_lon=lon,
                target_length_km=target_length_km,
                length_range=length_range,
            )

        return jsonify({
            "points": result.get("points", points),
            "optimized_points": result["points"],
            "routes": result.get("routes", []),
            "route": result["route"],
            "score": result["score"],
            "center": {"lat": lat, "lon": lon},
            "size_m": result.get("effective_size_m", SHAPE_HALF_SIZE_M),
            "message": "Оптимизация завершена.",
            "target_length_km": target_length_km,
            "actual_length_km": result.get("actual_length_km"),
            "length_range": length_range,
            "access": access,
            "ai_used": result.get("ai_used", False),
            "ai_log": result.get("ai_log", []),
            "improvement_percent": result.get("improvement_percent", 0),
            "timing": result.get("timing", {}),
        })

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    except Exception as error:
        return _error_response("UPLOAD", error)

    finally:
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except OSError:
                logger.exception("Не удалось удалить временный файл")


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    payload = request.get_json(silent=True) or {}

    user_id = payload.get("user_id", "demo")
    use_qwen = bool(payload.get("use_qwen", False))

    try:
        profile = build_profile(payload.get("profile"))

        workout, trace, _ = agent_module.recommend_workout_tool(
            profile, use_qwen=use_qwen
        )

        # Не записываем профиль автоматически через этот endpoint.
        return jsonify({
            "workout": workout,
            "trace": trace,
            "profile": profile,
            "memory_saved": False,
            "message": (
                "Рекомендация рассчитана. Для сохранения профиля "
                "нужно отдельное подтверждение."
            ),
        })

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    except Exception as error:
        return _error_response("RECOMMEND", error)


@app.route("/api/garmin", methods=["POST"])
def api_garmin():
    payload = request.get_json(silent=True) or {}

    preferences = payload.get("preferences") or {}
    raw_date = payload.get("date")

    try:
        as_of = date.fromisoformat(raw_date) if raw_date else date.today()
    except (TypeError, ValueError):
        return jsonify({"error": "Некорректная дата."}), 400

    try:
        agent_module._ensure_training_path()
        from training_agent.garmin import load_profile

        profile = load_profile(preferences, as_of)

        # Получаем данные, но не сохраняем их в долговременную память.
        return jsonify({
            "profile": profile,
            "source": "garmin",
            "memory_saved": False,
            "message": "Данные получены. Сохранение требует подтверждения.",
        })

    except RuntimeError:
        return jsonify({
            "error": "Garmin временно недоступен.",
            "source": "garmin",
        }), 503

    except Exception as error:
        return _error_response("GARMIN", error)


@app.route("/api/chat", methods=["POST"])
def api_chat():
    payload = request.get_json(silent=True) or {}

    user_id = payload.get("user_id", "demo")
    message = payload.get("message", "")
    confirmed = payload.get("confirmed") is True
    use_qwen = bool(payload.get("use_qwen", False))
    profile = payload.get("profile")

    try:
        safe_id = memory_module.safe_user_id(user_id)

        # Подтверждение очистки должно соответствовать запросу,
        # который пользователь отправил непосредственно перед этим.
        pending = session.get("pending_clear_memory")

        if confirmed:
            if not pending or pending.get("user_id") != safe_id:
                confirmed = False
            elif pending.get("message") != str(message).strip():
                confirmed = False
            else:
                session.pop("pending_clear_memory", None)

        result = agent_module.run_agent(
            safe_id,
            message,
            confirmed=confirmed,
            use_qwen=use_qwen,
            profile=profile,
        )

        if result.get("needs_confirmation") and result.get("action") == "clear_memory":
            session["pending_clear_memory"] = {
                "user_id": safe_id,
                "message": str(message).strip(),
            }
        elif result.get("kind") == "action_done":
            session.pop("pending_clear_memory", None)

        return jsonify(result)

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    except Exception as error:
        return _error_response("CHAT", error)


@app.route("/api/chat/new", methods=["POST"])
def api_chat_new():
    payload = request.get_json(silent=True) or {}
    user_id = payload.get("user_id", "demo")

    try:
        safe_id = memory_module.safe_user_id(user_id)
        session.pop("pending_clear_memory", None)
        return jsonify(agent_module.new_chat(safe_id))

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    except Exception as error:
        return _error_response("CHAT_NEW", error)


@app.route("/api/memory", methods=["GET", "POST"])
def api_memory():
    if request.method == "GET":
        user_id = request.args.get("user_id", "demo")

        try:
            data = memory_module.load_memory(user_id)
            data = dict(data)
            data["history"] = data.get("history", [])[-30:]
            return jsonify(data)

        except ValueError as error:
            return jsonify({"error": str(error)}), 400

        except Exception as error:
            return _error_response("MEMORY_READ", error)

    payload = request.get_json(silent=True) or {}
    user_id = payload.get("user_id", "demo")

    try:
        memory_module.safe_user_id(user_id)

        # Запись долговременных данных через этот endpoint запрещена
        # без отдельного подтверждения.
        if "profile" in payload or payload.get("fact"):
            return jsonify({
                "error": "Сохранение требует отдельного подтверждения.",
                "needs_confirmation": True,
            }), 403

        return jsonify(memory_module.load_memory(user_id))

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    except Exception as error:
        return _error_response("MEMORY_WRITE", error)


@app.route("/api/agent/info", methods=["GET"])
def api_agent_info():
    return jsonify(agent_module.agent_info())


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )
