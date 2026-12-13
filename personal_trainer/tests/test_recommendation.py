import json
import unittest
from pathlib import Path

from training_agent.core import recommend


class RecommendationTest(unittest.TestCase):
    def setUp(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "health_profile.json"
        self.profile = json.loads(example.read_text(encoding="utf-8"))

    def test_rejects_choice_outside_allowed_workouts(self):
        def select(context):
            self.assertEqual(set(context["allowed_workouts"]), {"rest", "recovery", "easy"})
            self.assertNotIn("target_hr", context["allowed_workouts"]["easy"])
            return "interval"

        workout, trace = recommend(self.profile, select)

        self.assertEqual(workout["workout_type"], "recovery")
        self.assertEqual(trace["readiness_score"], 80)
        self.assertTrue(trace["selection"].startswith("fallback:"))

    def test_missing_history_limits_training(self):
        self.profile["activity_history_start"] = None

        _, trace = recommend(self.profile)

        self.assertIsNone(trace["readiness_score"])
        self.assertEqual(trace["allowed_types"], ["rest", "recovery", "easy"])

    def test_incomplete_score_uses_available_recovery_signals(self):
        self.profile.update(
            sleep_hours=7.4,
            resting_hr=53,
            hrv=None,
            workouts=[{"date": self.profile["as_of"], "running_km": 3.6, "intensity": "easy"}],
        )

        workout, trace = recommend(self.profile)

        self.assertIsNone(trace["readiness_score"])
        self.assertIsNone(trace["features"]["weekly_load_ratio"])
        self.assertEqual(workout["workout_type"], "easy")
        self.assertIn("пульс в покое не выше обычного", workout["reason"])

        for updates in ({"sleep_hours": 5}, {"resting_hr": None}, {"activity_history_start": None}):
            with self.subTest(updates=updates):
                workout, _ = recommend({**self.profile, **updates})
                self.assertEqual(workout["workout_type"], "recovery")

    def test_invalid_source_readiness_reports_allowed_values(self):
        self.profile["source_readiness"] = "invalid"

        with self.assertRaisesRegex(ValueError, "source_readiness.*null, low, medium, high"):
            recommend(self.profile)
