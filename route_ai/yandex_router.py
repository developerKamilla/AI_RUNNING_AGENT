"""Yandex walking transport. Never propagate errors containing the request URL."""
import math
import os

import requests


def walking_route(waypoints):
    key = os.getenv("YANDEX_ROUTING_API_KEY")
    if not key:
        return {"status": "missing_key"}
    if not 2 <= len(waypoints) <= 25 or any(
        len(point) != 2 or not (-180 <= point[0] <= 180 and -90 <= point[1] <= 90) for point in waypoints
    ):
        return {"status": "invalid_waypoints"}
    try:
        response = requests.get(
            "https://api.routing.yandex.net/v2/route",
            params={"apikey": key, "mode": "walking",
                    "waypoints": "|".join(f"{lat:.7f},{lon:.7f}" for lon, lat in waypoints)},
            timeout=(4, 12),
        )
        if response.status_code != 200:
            return {"status": "provider_error", "http_status": response.status_code}
        legs = response.json()["route"]["legs"]
        if len(legs) != len(waypoints) - 1:
            return {"status": "no_route"}
        coordinates = []
        distance = 0
        for leg in legs:
            if leg["status"] != "OK":
                return {"status": "no_route"}
            for step in leg["steps"]:
                length = float(step["length"])
                if not math.isfinite(length) or length < 0:
                    return {"status": "invalid_response"}
                distance += length
                for lat, lon in step["polyline"]["points"]:
                    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                        return {"status": "invalid_response"}
                    point = [lon, lat]
                    if not coordinates or coordinates[-1] != point:
                        coordinates.append(point)
        if not 3 <= len(coordinates) <= 30000 or distance <= 0:
            return {"status": "no_route"}
        if coordinates[0] != coordinates[-1]:
            return {"status": "not_closed"}
    except (requests.RequestException, KeyError, ValueError, TypeError):
        return {"status": "provider_error"}
    return {"status": "ok", "route": coordinates, "actual_length_km": distance / 1000}
