"""End-to-end tests use the shipped CNN weights and a real temporary SQLite DB."""
import copy
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from src.models.predictCNN import CNNPredictor
from src.service.state import StateStore
from src.service.worker import InferenceWorker
from test_marketscreener_adapter import START, envelope, item


ROOT = Path(__file__).resolve().parents[1]


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "state.sqlite3"
        self.store = StateStore(self.path, mode="replay")
        self.addCleanup(lambda: self.store.close())
        self.predictor = CNNPredictor(ROOT / "deployment/cnn65/no_rd")
        self.worker = InferenceWorker(self.predictor, self.store, bundle_id="test-bundle",
                                      allow_inferred_timestamps=True, mode="replay")

    def process(self, value, now=None):
        now = now if now is not None else value["windowEndTimestamp"] + 90_000
        payload = envelope([value])
        payload["generatedAt"] = datetime.fromtimestamp(now / 1000, timezone.utc).isoformat()
        return self.worker.process(payload, now_ms=now)[0]

    def test_real_model_ready_result_reaches_persistent_receiver_once(self):
        result = self.process(item())
        self.assertEqual(result["status"], "READY")
        self.assertIn(result["direction"], [-1, 0, 1])
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1., places=5)
        self.assertEqual(result["windowEndTimestamp"], START + 3_780_000)
        self.assertEqual(result["bundleId"], "test-bundle")
        self.assertEqual(result["timeframe"], "1m")
        self.assertEqual(result["mode"], "replay")
        self.assertNotIn("signal", result)
        duplicate = self.process(item())
        self.assertEqual(duplicate["status"], "DUPLICATE")
        self.assertNotIn("direction", duplicate)
        self.assertEqual(self.store.summary()["predictions"], 1)

    def test_unknown_symbol_warmup_survives_restart_and_freezes(self):
        self.predictor.normalizer.new_symbol_warmup_minutes = 66
        first = item("UNSEEN")
        result = self.process(first)
        self.assertEqual((result["status"], result["pointsCollected"]), ("WARMUP", 64))
        self.assertEqual(self.process(first)["pointsCollected"], 64)
        self.store.close()
        self.store = StateStore(self.path, mode="replay")
        self.worker = InferenceWorker(self.predictor, self.store, bundle_id="test-bundle",
                                      allow_inferred_timestamps=True, mode="replay")
        # RD values follow absolute bar indices, so overlapping observations are identical.
        second = item("UNSEEN", START + 120_000)
        second["features"] = first["features"][2:] + [[64., 10., 11., 9., 10.5, 20.],
                                                     [65., 10., 11., 9., 10.5, 20.]]
        result = self.process(second)
        self.assertEqual(result["status"], "WARMUP")
        calibration = copy.deepcopy(self.predictor.normalizer.stats["UNSEEN"])
        self.assertEqual(calibration["n_rows"], 66)
        third = copy.deepcopy(second)
        third["windowStartTimestamp"] += 60_000
        third["windowEndTimestamp"] += 60_000
        third["features"] = second["features"][1:] + [[66., 10., 11., 9., 10.5, 20.]]
        fresh_predictor = CNNPredictor(ROOT / "deployment/cnn65/no_rd")
        fresh_predictor.normalizer.new_symbol_warmup_minutes = 66
        self.worker = InferenceWorker(fresh_predictor, self.store, bundle_id="test-bundle",
                                      allow_inferred_timestamps=True, mode="replay")
        result = self.process(third)
        self.assertEqual(result["status"], "READY")
        self.assertEqual(fresh_predictor.normalizer.stats["UNSEEN"], calibration)
        self.assertEqual(self.store.summary()["predictions"], 1)

    def test_stale_open_invalid_and_nonready_windows_never_predict(self):
        base = item()
        cases = [(base, base["windowEndTimestamp"] + 16 * 60_000, "STALE"),
                 (base, base["windowEndTimestamp"] + 30_000, "WARMUP")]
        for value, now, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(self.process(value, now)["status"], expected)
        bad = item()
        bad["features"][0][1] = float("nan")
        self.assertEqual(self.process(bad)["status"], "ERROR")
        not_ready = item()
        not_ready.update(state="WARMUP", pointsCollected=20)
        self.assertEqual(self.process(not_ready)["status"], "WARMUP")
        self.assertEqual(self.store.summary()["predictions"], 0)
        self.assertEqual(self.store.summary()["candles"], 0)

    def test_changed_closed_bar_and_out_of_order_windows_are_rejected(self):
        self.process(item())
        changed = item()
        changed["features"][-1][4] = 10.6
        self.assertEqual(self.process(changed)["status"], "ERROR")
        older = item(start=START - 60_000)
        self.assertEqual(self.process(older)["status"], "ERROR")
        self.assertEqual(self.store.summary()["predictions"], 1)

    def test_gap_restarts_contiguous_warmup_without_inventing_bars(self):
        self.predictor.normalizer.new_symbol_warmup_minutes = 66
        self.process(item("UNSEEN"))
        later = item("UNSEEN", START + 80 * 60_000)
        result = self.process(later)
        self.assertEqual((result["status"], result["pointsCollected"]), ("WARMUP", 64))
        self.assertNotIn("UNSEEN", self.predictor.normalizer.stats)

    def test_one_bad_item_does_not_discard_other_instruments(self):
        bad = item("AKE")
        bad["features"].pop()
        results = self.worker.process(envelope([bad, item()]), now_ms=START + 3_870_000)
        self.assertEqual([r["status"] for r in results], ["ERROR", "READY"])
        self.assertEqual(self.store.summary()["predictions"], 1)

    def test_wrong_envelope_or_duplicate_symbols_cannot_partially_predict(self):
        value = envelope([item(), item()])
        with self.assertRaises(ValueError):
            self.worker.process(value, now_ms=START + 3_870_000)
        self.assertEqual(self.store.summary()["predictions"], 0)

    def test_live_database_cannot_be_reused_for_historical_replay(self):
        self.store.close()
        with self.assertRaises(ValueError):
            StateStore(self.path, mode="live")

    def test_rd_bundle_requires_observed_rd_provenance(self):
        rd_model = CNNPredictor(ROOT / "deployment/cnn65/rd")
        worker = InferenceWorker(rd_model, self.store, bundle_id="experimental", mode="replay",
                                 allow_inferred_timestamps=True)
        value = item()
        value.pop("rdProvenance")
        result = worker.process(envelope([value]), now_ms=START + 3_870_000)[0]
        self.assertEqual(result["status"], "ERROR")


if __name__ == "__main__":
    unittest.main()
