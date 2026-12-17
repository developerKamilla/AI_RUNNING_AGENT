import unittest
from unittest.mock import patch

import networkx as nx

from route_ai.territory import build_checked_route, check_with_agent


class TerritoryTest(unittest.TestCase):
    def test_mcp_night_closure_triggers_detour_and_links(self):
        coordinates = [(37.5545, 55.715), (37.5585, 55.715),
                       (37.5545, 55.716), (37.5585, 55.716)]
        graph = nx.MultiDiGraph()
        for node, (lon, lat) in enumerate(coordinates):
            graph.add_node(node, x=lon, y=lat)
        graph.add_edges_from([(0, 1), (0, 2), (2, 3), (3, 1), (1, 0), (1, 3), (3, 2), (2, 0)])

        def optimize(*args, graph, **kwargs):
            path = nx.shortest_path(graph, 0, 1) + nx.shortest_path(graph, 1, 0)[1:]
            return {"routes": [{"route": [coordinates[node] for node in path]}]}

        with patch("route_ai.territory.load_graph", return_value=graph), patch(
            "route_ai.territory.optimize_route", side_effect=optimize,
        ) as builder:
            result, report = build_checked_route([], 55.715, 37.5545, 5, None, "2026-12-17T23:10", 45)
        self.assertEqual(builder.call_count, 2)
        self.assertEqual(report["status"], "detoured")
        self.assertIn("square-hours", {source["id"] for source in report["sources"]})
        self.assertIn(coordinates[2], result["routes"][0]["route"])
        self.assertFalse(check_with_agent(result["routes"][0]["route"], "2026-12-17T23:10", 45)["blocked"])

    def test_uncovered_location_is_unknown(self):
        report = check_with_agent([[37.62, 55.75], [37.625, 55.75]], "2026-12-17T23:10", 45)
        self.assertEqual(report["status"], "unknown")
        self.assertEqual(report["sources"], [])

    def test_yandex_walking_payload_and_coordinate_order(self):
        from route_ai.yandex_router import walking_route

        start, end = [37.56, 55.71], [37.57, 55.72]
        step = {"length": 800, "polyline": {"points": [start[::-1], end[::-1], start[::-1]]}}
        with patch.dict("os.environ", {"YANDEX_ROUTING_API_KEY": "test"}), patch(
            "route_ai.yandex_router.requests.get",
        ) as get:
            get.return_value.status_code = 200
            get.return_value.json.return_value = {"route": {"legs": [{"status": "OK", "steps": [step]}]}}
            result = walking_route([start, start])
        self.assertEqual(result["route"], [start, end, start])
        self.assertEqual(get.call_args.kwargs["params"]["mode"], "walking")

    def test_embankment_applies_only_during_published_interval(self):
        crossing = [[37.5647, 55.7107], [37.5647, 55.7117]]
        active = check_with_agent(crossing, "2026-12-17T10:00", 45)
        expired = check_with_agent(crossing, "2027-01-02T10:00", 45)
        self.assertIn("works", {rule["source"] for rule in active["blocked"]})
        self.assertNotIn("works", {rule["source"] for rule in expired["blocked"]})
