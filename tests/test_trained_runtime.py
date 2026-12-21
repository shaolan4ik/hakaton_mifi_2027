"""Exercise the default LightGBM service and charts without training or API."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from streamlit.testing.v1 import AppTest

from src.service import charts, worker
from src.service.state import StateStore
from src.transport.marketscreener import utc_ms

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = "deployment/lightgbm"


def show(database):
    from src.service.charts import render
    render(database)


class TrainedRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix="ms-lightgbm-runtime-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = json.loads((ROOT / "configs/marketscreener-trained.json").read_text("utf-8"))
        (self.root / "configs").mkdir()
        (self.root / "configs/marketscreener-trained.json").write_text(json.dumps(self.config), encoding="utf-8")
        torch.set_num_threads(1)

    def copy_lightgbm_bundle(self):
        output = self.root / MODEL_DIR
        output.mkdir(parents=True)
        for name in ("config.json", "lgb_12_final.txt", "FEATURE_COLS_FINAL.json", "features_final.py"):
            shutil.copy2(ROOT / MODEL_DIR / name, output / name)

    def test_missing_deployment_bundle_fails(self):
        with patch.object(worker, "ROOT", self.root):
            with self.assertRaisesRegex(ValueError, rf"{MODEL_DIR}.*lgb_12_final\.txt"):
                worker.load_model_workers(self.config, object(), mode="replay")
        self.assertFalse((self.root / "deployment").exists())

    def test_worker_and_chart_cli_default_to_the_same_profile(self):
        with patch.object(worker, "ROOT", self.root), patch.object(worker, "_run", return_value=0) as run:
            self.assertEqual(worker.main(["--status"]), 0)
            self.assertEqual(run.call_args.args[1]["models"], [
                {"label": "LightGBM", "type": "lightgbm", "directory": MODEL_DIR},
            ])
        with patch.object(charts, "ROOT", self.root), patch.object(charts, "render") as render:
            charts.main(["--replay"])
            self.assertEqual(render.call_args.args[0], self.root / self.config["replay_database"])

    def test_deployed_lightgbm_reaches_both_charts_without_an_artifacts_directory(self):
        self.copy_lightgbm_bundle()
        with patch.object(charts, "ROOT", self.root):
            database = charts.chart_database(replay=True)
        with StateStore(database, mode="replay") as store:
            with patch.object(worker, "ROOT", self.root):
                models = worker.load_model_workers(self.config, store, mode="replay")
            bundle_id = worker.bundle_fingerprint(self.root / MODEL_DIR, "lightgbm")
            self.assertEqual([entry["bundleId"] for entry in models.registry], [bundle_id])
            for name in ["response_001.json", "response_002.json"]:
                payload = json.loads((ROOT / "fixtures/marketscreener" / name).read_text("utf-8-sig"))
                results = models.process(payload, now_ms=utc_ms(payload["generatedAt"]))
                self.assertFalse(any(item["status"] == "ERROR" for item in results))
            saved = store.latest_predictions(1000)
            self.assertEqual({item["bundleId"] for item in saved}, {bundle_id})
            store.set_health({"running": False, "models": models.registry, "bundleId": bundle_id})
        app = AppTest.from_function(show, args=(str(database),), default_timeout=15).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.get("arrow_vega_lite_chart")), 2)
        self.assertEqual(app.selectbox[1].options, ["LightGBM"])
        self.assertEqual(app.selectbox[1].value, "LightGBM")
        self.assertFalse((self.root / "artifacts").exists())


if __name__ == "__main__":
    unittest.main()
