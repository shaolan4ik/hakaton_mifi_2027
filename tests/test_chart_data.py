"""The two plots must show observed close and actual model outputs, without filling gaps."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.service.chart_data import load_chart_data
from src.service.state import StateStore


START = 1_797_612_240_000


def candle(minute, close):
    return {"symbol": "SOXS", "timestamp": START + minute * 60_000,
            "rd_value": 123., "open": 10., "high": 20., "low": 5.,
            "close": close, "volume": 2.}


def prediction(end, direction, bundle="current"):
    return {"schemaVersion": "direction-result-v1", "mode": "replay",
            "processingId": f"{bundle}-{end}", "bundleId": bundle,
            "modelName": "cnn65", "modelVersion": "v1", "symbol": "SOXS",
            "timeframe": "1m", "windowEndTimestamp": end,
            "generatedAt": "2026-12-18T17:48:25.588Z", "status": "READY", "reason": None,
            "direction": direction, "directionName": "BUY_HOLD" if direction == 1 else "SELL_HOLD",
            "confidence": .7, "probabilities": {"-1": .2, "0": .1, "1": .7},
            "windowStartTimestamp": end - 63 * 60_000, "targetTimestamp": end + 60_000,
            "windowCloseTimestamp": end + 60_000, "normalizationSource": "train",
            "timestampSource": "confirmed_ready_grid", "sourceGeneratedAt": "2026-12-18T17:48:25.588Z"}


class ChartDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "charts.sqlite3"

    def create_state(self, *, predict=True):
        with StateStore(self.path, mode="replay") as store:
            with store.transaction():
                store.ingest("SOXS", [candle(0, 10.5), candle(1, 12.)], retain=1440)
                if predict:
                    store.save_prediction("current", "SOXS", START + 60_000, "hash",
                                          prediction(START + 60_000, 1))
                store.save_status("current", "SOXS", {"status": "READY" if predict else "WARMUP",
                                                        "pointsCollected": 2, "expectedPoints": 1440})
            store.set_health({"bundleId": "current", "running": False})

    def test_close_price_and_prediction_have_correct_times_and_no_price_forecast(self):
        self.create_state()
        data = load_chart_data(self.path, "SOXS")
        self.assertEqual(data["prices"]["close"].tolist(), [10.5, 12.])
        self.assertEqual(data["predictions"]["direction"].tolist(), [1])
        self.assertEqual(data["prices"]["time"].iloc[0].value // 1_000_000, START + 60_000)
        self.assertEqual(data["predictions"]["time"].iloc[0].value // 1_000_000, START + 120_000)
        self.assertEqual(data["mode"], "replay")

    def test_warmup_does_not_create_a_fake_neutral_prediction(self):
        self.create_state(predict=False)
        data = load_chart_data(self.path, "SOXS")
        self.assertEqual(len(data["prices"]), 2)
        self.assertTrue(data["predictions"].empty)
        self.assertEqual(data["status"]["status"], "WARMUP")

    def test_predictions_from_another_model_are_not_mixed(self):
        self.create_state()
        with StateStore(self.path, mode="replay") as store:
            with store.transaction():
                store.save_prediction("old-model", "SOXS", START + 60_000, "hash",
                                      prediction(START + 60_000, -1, "old-model"))
        self.assertEqual(load_chart_data(self.path, "SOXS")["predictions"]["direction"].tolist(), [1])

    def test_model_selection_changes_only_the_prediction_series(self):
        self.create_state()
        with StateStore(self.path, mode="replay") as store:
            with store.transaction():
                store.save_prediction("other", "SOXS", START + 60_000, "hash",
                                      prediction(START + 60_000, -1, "other"))
            store.set_health({"bundleId": "current", "running": False,
                              "models": [{"bundleId": "current", "label": "CNN65"},
                                         {"bundleId": "other", "label": "CNN EMA"}]})
        first = load_chart_data(self.path, "SOXS")
        second = load_chart_data(self.path, "SOXS", bundle_id="other")
        self.assertEqual(first["prices"]["close"].tolist(), second["prices"]["close"].tolist())
        self.assertEqual(first["predictions"]["direction"].tolist(), [1])
        self.assertEqual(second["predictions"]["direction"].tolist(), [-1])
        self.assertEqual([m["label"] for m in second["models"]], ["CNN65", "CNN EMA"])

    def test_reading_does_not_create_or_modify_database(self):
        with self.assertRaises(FileNotFoundError):
            load_chart_data(self.path)
        self.assertFalse(self.path.exists())
        self.create_state()
        before = hashlib.sha256(self.path.read_bytes()).hexdigest()
        load_chart_data(self.path)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), before)

    def test_gaps_split_lines_instead_of_inventing_intermediate_values(self):
        self.create_state()
        with StateStore(self.path, mode="replay") as store:
            with store.transaction():
                store.ingest("SOXS", [candle(3, 13.)], retain=1440)
                store.save_prediction("current", "SOXS", START + 180_000, "hash",
                                      prediction(START + 180_000, -1))
        data = load_chart_data(self.path, "SOXS")
        self.assertEqual(data["prices"]["close"].tolist(), [10.5, 12., 13.])
        self.assertEqual(data["prices"]["segment"].tolist(), [0, 0, 1])
        self.assertEqual(data["predictions"]["segment"].tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
