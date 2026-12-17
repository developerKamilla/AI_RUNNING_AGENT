"""Local MCP server for evidence-backed route access checks."""
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from pyproj import Transformer
from shapely.geometry import LineString, box, mapping
from shapely.ops import transform

from route_ai.yandex_router import walking_route

MOSCOW = ZoneInfo("Europe/Moscow")
SOURCES = {item["id"]: item for item in json.loads(
    Path(__file__).with_name("luzhniki").joinpath("sources.json").read_text(encoding="utf-8")
)}
# Conservative approximate envelope, not the operator's surveyed boundary.
SQUARE = [37.5550, 55.7142, 37.5579, 55.7158]
DISTRICT = box(37.539, 55.709, 37.574, 55.726)
# Traced orange pedestrian closure and red pedestrian/vehicle closure from
# the official 1500 × 900 schematic, aligned against five mapped landmarks.
SCHEME_URL = "https://www.luzhniki.ru/media/images/Novaia_fXdfFc9.original.jpg"
_EMBANKMENT_LINES = [
    [(37.560225, 55.710709), (37.561117, 55.710671), (37.562708, 55.710844),
     (37.564703, 55.711205), (37.566722, 55.711762)],
    [(37.566722, 55.711762), (37.567859, 55.712118), (37.568722, 55.712374)],
]
_TO_METERS = Transformer.from_crs(4326, 32637, always_xy=True).transform
_TO_WGS84 = Transformer.from_crs(32637, 4326, always_xy=True).transform
EMBANKMENT = [transform(_TO_WGS84, transform(_TO_METERS, LineString(line)).buffer(25))
              for line in _EMBANKMENT_LINES]
TOOLS = [{"name": "check_route_access",
          "description": "Check a walking route against published Luzhniki access rules",
          "inputSchema": {"type": "object", "required": ["route", "departure", "duration"],
                          "properties": {"route": {"type": "array", "minItems": 2, "maxItems": 30000,
                                                    "items": {"type": "array", "minItems": 2, "maxItems": 2,
                                                              "items": {"type": "number"}}},
                                         "departure": {"type": "string"},
                                         "duration": {"type": "integer", "minimum": 1, "maximum": 1440}}}}]

TOOLS.append({
    "name": "walking_route", "description": "Get pedestrian geometry from Yandex Router API",
    "inputSchema": {"type": "object", "required": ["waypoints"], "properties": {
        "waypoints": {"type": "array", "minItems": 2, "maxItems": 25,
                      "items": {"type": "array", "minItems": 2, "maxItems": 2,
                                "items": {"type": "number"}}}}},
})


def retrieve_pages(queries):
    index = Path(__file__).with_name("luzhniki") / "page_index.local.json"
    if not index.exists():
        return []
    terms = set(re.findall(r"[а-яё]{4,}", " ".join(queries).lower()))
    rows = json.loads(index.read_text(encoding="utf-8"))
    ranked = [(sum(term in row["text"].lower() for term in terms), row) for row in rows
              if row["page"] is not None]
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [{"id": f'{row["id"]}-{row["page"]}', "title": row["title"],
             "url": row["url"], "section": (f'Страница {row["page"]} (справочный документ)'
                                           if row["page"] is not None else row["section"])}
            for score, row in ranked[:3] if score >= 3]


def check_route_access(route, departure, duration):
    if not 2 <= len(route) <= 30000 or any(
        len(point) != 2 or not (-180 <= point[0] <= 180 and -90 <= point[1] <= 90) for point in route
    ):
        raise ValueError("Invalid route coordinates")
    if type(duration) is not int or not 1 <= duration <= 1440:
        raise ValueError("Invalid duration")
    start = datetime.fromisoformat(departure)
    start = start.astimezone(MOSCOW) if start.tzinfo else start.replace(tzinfo=MOSCOW)
    end = start + timedelta(minutes=duration)
    line = LineString(route)
    if not DISTRICT.intersects(line):
        return {"status": "unknown", "notes": ["Маршрут вне зоны проверки Лужников."],
                "sources": [], "blocked": []}
    hits_square = line.intersects(box(*SQUARE))
    active_works = start.date().isoformat() <= "2026-12-31" and end.date().isoformat() >= "2026-10-30"
    opens = start.replace(hour=6, minute=0, second=0, microsecond=0)
    closes = opens.replace(hour=23)
    blocked = []
    notes = ["Проверены опубликованные ограничения из локального индекса. Неучтённые проходы и оперативные перекрытия остаются непроверенными."]
    matches = ["general"]
    if hits_square:
        matches.extend(("square-hours", "square-map"))
        if start < opens or end > closes:
            blocked.append({"bounds": SQUARE, "source": "square-hours"})
            notes.append("В запланированном интервале Центральная площадь закрыта. Для обхода используется приближённая зона с запасом.")
    if active_works:
        matches.extend(("works", "embankment", "gates", "october", "december"))
        notes.append("Коридор перекрытия набережной оцифрован по официальной схеме с запасом 25 м. Координаты приблизительные.")
        for zone in EMBANKMENT:
            if zone.intersects(line):
                blocked.append({"geometry": mapping(zone), "source": "works", "scheme": SCHEME_URL})
    if hits_square and end.date().isoformat() >= "2026-11-27" and start.date().isoformat() <= "2026-12-17":
        matches.extend(("rink-rules", "rink-opening"))
        if not blocked:
            blocked.append({"bounds": SQUARE, "source": "rink-rules"})
            notes.append("Ледовая площадка требует билета. Зона катка исключается из свободного пешеходного маршрута с запасом.")
    return {"status": "blocked" if blocked else "unknown", "notes": notes, "blocked": blocked,
            "sources": [SOURCES[key] for key in matches] + retrieve_pages([SOURCES[key]["summary"] for key in matches])}


def serve():
    handlers = {"check_route_access": check_route_access, "walking_route": walking_route}
    for line in sys.stdin:
        request = None
        try:
            request = json.loads(line)
            method = request["method"]
            if "id" not in request:
                continue
            if method == "initialize":
                result = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}},
                          "serverInfo": {"name": "luzhniki-access", "version": "1.0.0"}}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call" and request["params"]["name"] in handlers:
                report = handlers[request["params"]["name"]](**request["params"]["arguments"])
                result = {"content": [{"type": "text", "text": json.dumps(report, ensure_ascii=False)}]}
            else:
                print(json.dumps({"jsonrpc": "2.0", "id": request["id"],
                                  "error": {"code": -32601, "message": "Method not found"}}), flush=True)
                continue
            print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
        except (KeyError, TypeError, ValueError):
            identifier = request.get("id") if isinstance(request, dict) else None
            print(json.dumps({"jsonrpc": "2.0", "id": identifier,
                              "error": {"code": -32602, "message": "Invalid request or parameters"}}), flush=True)


if __name__ == "__main__":
    serve()
