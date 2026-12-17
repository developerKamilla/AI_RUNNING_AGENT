import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import osmnx as ox

from main import app
from route_ai import memory
from route_ai.osm_router import filter_walking_graph


ROOT = Path(__file__).resolve().parent


class WebFlowTest(unittest.TestCase):
    def test_workout_distance_reaches_route_optimizer(self):
        profile = json.loads((ROOT / "personal_trainer/examples/health_profile.json").read_text())
        graph = filter_walking_graph(ox.load_graphml(ROOT / "moscow_walk.graphml"))
        client = app.test_client()

        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.dict(app.config, {"UPLOAD_FOLDER": temp_dir}),
            patch.object(memory, "MEMORY_DIR", temp_dir),
            patch("route_ai.optimizer.load_graph", return_value=graph),
            patch("route_ai.optimizer.ask_qwen_json", side_effect=RuntimeError("offline test")),
        ):
            workout = client.post("/api/recommend", json={"profile": profile, "user_id": "web-flow"})
            self.assertEqual(workout.status_code, 200, workout.get_json())
            distance = workout.json["workout"]["distance_km"]

            chat = client.post("/api/chat", json={
                "user_id": "web-flow", "message": "Какая тренировка мне сегодня подходит?",
            })
            self.assertEqual(chat.status_code, 200, chat.get_json())
            self.assertEqual(chat.json["workout"]["distance_km"], distance)

            route = client.post("/upload", data={
                "image": (io.BytesIO((ROOT / "test_square.png").read_bytes()), "square.png"),
                "lat": "55.7539",
                "lon": "37.6208",
                "target_length_km": str(distance),
            })
            self.assertEqual(route.status_code, 200, route.get_json())
            self.assertEqual(route.json["target_length_km"], distance)
            self.assertGreater(route.json["actual_length_km"], 0)
            start_node = ox.distance.nearest_nodes(graph, X=37.6208, Y=55.7539)
            start = [graph.nodes[start_node]["x"], graph.nodes[start_node]["y"]]
            for candidate in route.json["routes"]:
                self.assertEqual(candidate["route"][0], start)
                self.assertEqual(candidate["route"][-1], start)
                self.assertEqual(candidate["points"][0], [.5, .5])
