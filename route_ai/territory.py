"""Coordinate route building and the local territory-checking agent."""
from datetime import datetime
import json
import logging
import os
import subprocess
import sys

import networkx as nx
from shapely.geometry import LineString, Point, box, shape, mapping
from shapely.ops import unary_union

from route_ai.optimizer import optimize_route
from route_ai.osm_router import load_graph

LOGGER = logging.getLogger(__name__)


def call_mcp(tool, arguments):
    def request(identifier, method, params):
        return {"jsonrpc": "2.0", "id": identifier, "method": method, "params": params}

    messages = [
        request(1, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                  "clientInfo": {"name": "runform", "version": "1.0.0"}}),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        request(2, "tools/call", {"name": tool, "arguments": arguments}),
    ]
    try:
        process = subprocess.run(
            [sys.executable, "-m", "route_ai.territory_mcp"],
            input="".join(json.dumps(message) + "\n" for message in messages),
            capture_output=True, text=True, check=True, timeout=20,
        )
        replies = {reply["id"]: reply for reply in map(json.loads, process.stdout.splitlines())}
        if replies[1]["result"]["protocolVersion"] != "2025-03-26":
            raise ValueError("Unsupported MCP version")
        report = json.loads(replies[2]["result"]["content"][0]["text"])
    except (ValueError, TypeError, KeyError, IndexError, OSError, subprocess.SubprocessError) as error:
        LOGGER.warning("MCP %s failed: %s", tool, type(error).__name__)
        return {"status": "unavailable"}
    LOGGER.info("MCP %s status=%s", tool, report["status"])
    return report


def check_with_agent(route, departure, duration):
    report = call_mcp("check_route_access", {"route": route, "departure": departure, "duration": duration})
    if report["status"] == "unavailable":
        report.update(notes=["Сервис проверки доступности не ответил."], sources=[], blocked=[])
    return report


def apply_yandex(result, length_range):
    routed = []
    for candidate in result["routes"]:
        geometry = LineString(candidate["route"])
        count = min(25, len(candidate["route"]))
        waypoints = [list(geometry.interpolate(i / (count - 1), normalized=True).coords[0])
                     for i in range(count)]
        report = call_mcp("walking_route", {"waypoints": waypoints})
        if report["status"] != "ok":
            continue
        length = report["actual_length_km"]
        if length_range and not length_range[0] <= length <= length_range[1]:
            continue
        routed.append({**candidate, "route": report["route"], "actual_length_km": length,
                       "score": None, "router": "yandex"})
    if not routed:
        raise ValueError("Яндекс не вернул замкнутый пеший маршрут нужной длины. Проверьте ключ Router API или измените условия.")
    return {**result, **routed[0], "routes": routed}


def exclude_closed_zones(graph, closed, lon, lat):
    zone = unary_union([shape(item["geometry"]) if "geometry" in item else box(*item["bounds"])
                        for item in closed])
    if zone.covers(Point(lon, lat)):
        raise ValueError("Выбранный старт попал в зону ограничения. Выберите точку за её пределами.")

    def point(node):
        return graph.nodes[node]["x"], graph.nodes[node]["y"]

    def allowed_edge(u, v, key):
        edge = graph[u][v][key]
        geometry = edge.get("geometry")
        return not zone.intersects(geometry if geometry is not None else LineString([point(u), point(v)]))

    # Update the per-request graph once before the second search.
    west, south, east, north = zone.bounds
    removed = []
    for u, v, key, edge in graph.edges(keys=True, data=True):
        geometry = edge.get("geometry")
        if geometry is not None:
            x0, y0, x1, y1 = geometry.bounds
        else:
            a, b = point(u), point(v)
            x0, x1 = sorted((a[0], b[0]))
            y0, y1 = sorted((a[1], b[1]))
        if x0 <= east and west <= x1 and y0 <= north and south <= y1 and not allowed_edge(u, v, key):
            removed.append((u, v, key))
    graph.remove_edges_from(removed)
    graph.remove_nodes_from(list(nx.isolates(graph)))
    return graph


def build_checked_route(points, lat, lon, target, length_range, departure, duration):
    datetime.fromisoformat(departure)  # Validate before any network calls.
    if not 1 <= duration <= 1440:
        raise ValueError("Укажите длительность от 1 до 1440 минут.")
    graph = load_graph(lat, lon)
    use_yandex = bool(os.getenv("YANDEX_ROUTING_API_KEY"))

    def build():
        result = optimize_route(points, lat, lon, target_length_km=target, length_range=length_range, graph=graph)
        return apply_yandex(result, length_range) if use_yandex else result

    result = build()
    reports = [check_with_agent(candidate["route"], departure, duration) for candidate in result["routes"]]
    blocked = [rule for report in reports for rule in report["blocked"]]
    first_reports = reports
    zones = [{**rule, "geometry": rule.get("geometry") or mapping(box(*rule["bounds"]))}
             for rule in blocked]
    if blocked:
        try:
            exclude_closed_zones(graph, blocked, lon, lat)
            result = build()
        except ValueError as error:
            return None, {"status": "no_detour", "notes": [str(error)],
                          "sources": merge_sources(first_reports), "zones": zones}
        reports = [check_with_agent(candidate["route"], departure, duration) for candidate in result["routes"]]
        if any(report["status"] in ("blocked", "unavailable") for report in reports):
            return None, {"status": "no_detour", "notes": ["Не удалось подтвердить обход известного ограничения."],
                          "sources": merge_sources([*first_reports, *reports]), "zones": zones}
    notes = list(dict.fromkeys(note for report in reports for note in report["notes"]))
    notes.append("Маршрутизация: Яндекс Router API." if use_yandex else
                 "Маршрутизация: OpenStreetMap. Ключ Яндекс Router API не настроен.")
    if blocked:
        notes.insert(0, "Первый маршрут пересекал ограниченную зону. Построен и проверен обход.")
    return result, {"status": "detoured" if blocked else reports[0]["status"], "notes": notes,
                    "sources": merge_sources([*first_reports, *reports]), "zones": zones}


def merge_sources(reports):
    return list({source["id"]: source for report in reports for source in report["sources"]}.values())
