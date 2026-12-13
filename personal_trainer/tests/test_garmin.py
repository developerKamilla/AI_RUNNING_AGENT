import unittest
from datetime import date

from training_agent.garmin import resting_readings


class GarminTest(unittest.TestCase):
    def test_reads_resting_pulse_from_daily_summary_response(self):
        as_of = date(2026, 12, 8)
        payload = {"data": [
            {"calendarDate": "2026-12-07", "heartRate": {"restingValue": 55}},
            {"calendarDate": "2026-12-08", "heartRate": None},
        ]}

        self.assertEqual(resting_readings(payload, as_of), {"2026-12-07": 55})
        self.assertEqual(
            resting_readings([{"calendarDate": "2026-12-08", "restingHeartRate": 58}], as_of),
            {"2026-12-08": 58},
        )
