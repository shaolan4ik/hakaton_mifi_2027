"""All shipped bundles use one source response and retain independent model state."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.models.postprocessingCNN import StreamPostprocessor
from src.models.predictCNN import CNNPredictor
from src.service.state import StateStore
from src.service.worker import InferenceWorker, MultiModelWorker, load_model_workers
from test_marketscreener_adapter import START, envelope, item


ROOT = Path(__file__).resolve().parents[1]


class StreamPersistenceTests(unittest.TestCase):
    def test_restart_keeps_ema_confirmation_and_duplicate_behavior(self):
        down, up = np.array([.8, .1, .1]), np.array([.1, .1, .8])
        for method, parameter in [("ema", .5), ("confirm", 2), ("hysteresis", .2)]:
            with self.subTest(method=method):
                original = StreamPostprocessor(method, parameter)
                original.update("SOXS", 0, down)
                label = original.update("SOXS", 60_000, up)
                saved = json.loads(json.dumps(original.export_state("SOXS")))
                restored = StreamPostprocessor(method, parameter)
                restored.restore_state("SOXS", saved)
                self.assertEqual(restored.update("SOXS", 60_000, up), label)
                self.assertEqual(restored.update("SOXS", 120_000, up),
                                 original.update("SOXS", 120_000, up))


class MultiModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "models.sqlite3"
        self.store = StateStore(self.path, mode="replay")
        self.addCleanup(lambda: self.store.close())
        self.config = json.loads((ROOT / "configs/marketscreener.json").read_text(encoding="utf-8"))
        self.config["models"] = [
            {"label": "CNN65 no RD", "directory": "deployment/cnn65/no_rd"},
            {"label": "CNN65 RD", "directory": "deployment/cnn65/rd"},
            {"label": "CNN EMA", "directory": "deployment/cnn/no_rd"},
            {"label": "CNN RD hysteresis", "directory": "deployment/cnn/rd"},
        ]

    def group(self):
        return load_model_workers(self.config, self.store, mode="replay")

    def test_four_real_bundles_share_candles_but_not_predictions(self):
        group = self.group()
        fixture = json.loads((ROOT / "fixtures/marketscreener/response_001.json").read_text())
        results = group.process(fixture, now_ms=1_797_616_105_588)
        self.assertEqual(len(group.registry), 4)
        self.assertEqual(len({r["bundleId"] for r in results}), 4)
        self.assertEqual(sum(r["status"] == "READY" for r in results), 20)
        self.assertEqual(sum(r["status"] == "WARMUP" for r in results), 4)
        self.assertEqual(self.store.summary()["candles"], 384)
        self.assertEqual(self.store.summary()["predictions"], 20)
        repeated = group.process(fixture, now_ms=1_797_616_105_588)
        self.assertEqual(sum(r["status"] == "DUPLICATE" for r in repeated), 20)
        self.assertEqual(self.store.summary()["predictions"], 20)

    def test_missing_rd_provenance_only_blocks_rd_models(self):
        group = self.group()
        value = item()
        value.pop("rdProvenance", None)
        results = group.process(envelope([value]), now_ms=START + 3_870_000)
        self.assertEqual(sum(r["status"] == "READY" for r in results), 2)
        self.assertEqual(sum(r["status"] == "ERROR" for r in results), 2)

    def test_legacy_postprocessing_survives_real_worker_restart(self):
        predictor = CNNPredictor(ROOT / "deployment/cnn/no_rd")
        worker = InferenceWorker(predictor, self.store, bundle_id="legacy",
                                 allow_inferred_timestamps=True, mode="replay")
        value = item()
        worker.process(envelope([value]), now_ms=START + 3_870_000)
        before = predictor.stream.export_state("SOXS")
        fresh = CNNPredictor(ROOT / "deployment/cnn/no_rd")
        InferenceWorker(fresh, self.store, bundle_id="legacy", mode="replay")
        self.assertEqual(fresh.stream.export_state("SOXS"), before)

    def test_database_failure_rolls_back_postprocessing_memory(self):
        predictor = CNNPredictor(ROOT / "deployment/cnn/no_rd")
        worker = InferenceWorker(predictor, self.store, bundle_id="legacy",
                                 allow_inferred_timestamps=True, mode="replay")
        first = item()
        worker.process(envelope([first]), now_ms=START + 3_870_000)
        before = predictor.stream.export_state("SOXS")
        second = item(start=START + 60_000)
        second["features"] = first["features"][1:] + [[64., 10., 11., 9., 10.5, 20.]]
        self.store.db.execute("CREATE TRIGGER fail_insert BEFORE INSERT ON predictions "
                              "BEGIN SELECT RAISE(FAIL,'test failure'); END")
        result = worker.process(envelope([second]), now_ms=START + 3_930_000)[0]
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(predictor.stream.export_state("SOXS"), before)
        self.store.db.execute("DROP TRIGGER fail_insert")
        result = worker.process(envelope([second]), now_ms=START + 3_930_000)[0]
        self.assertEqual(result["status"], "READY")

    def test_rd_calibration_uses_only_bars_with_saved_observation_provenance(self):
        predictor = CNNPredictor(ROOT / "deployment/cnn65/rd")
        predictor.normalizer.new_symbol_warmup_minutes = 66
        worker = InferenceWorker(predictor, self.store, bundle_id="rd-warmup", mode="replay",
                                 allow_inferred_timestamps=True)
        source = item("UNSEEN")
        from src.transport.marketscreener import decode_window
        with self.store.transaction():
            self.store.ingest("UNSEEN", decode_window(source, allow_inferred_timestamps=True).candles, retain=1440)
        later = item("UNSEEN", START + 120_000)
        later["features"] = source["features"][2:] + [[64., 10., 11., 9., 10.5, 20.],
                                                     [65., 10., 11., 9., 10.5, 20.]]
        result = worker.process(envelope([later]), now_ms=START + 3_990_000)[0]
        self.assertEqual((result["status"], result["pointsCollected"]), ("WARMUP", 64))

    def test_future_rd_observation_does_not_block_no_rd_models(self):
        group = self.group()
        value = item()
        value["rdProvenance"][-1]["availableAt"] = START + 9_000_000
        results = group.process(envelope([value]), now_ms=START + 3_870_000)
        self.assertEqual(sum(r["status"] == "READY" for r in results), 2)
        self.assertEqual(sum(r["status"] == "ERROR" for r in results), 2)


if __name__ == "__main__":
    unittest.main()
