"""Контрактные проверки скрипта обучения LightGBM@12; обучение не запускается."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.trainLightGBM import (
    MINUTE_MS, apply_purge_embargo, build_windows, extract_features,
    load_config, prepare_output, val_metrics, validate_selection,
)

ROOT = Path(__file__).resolve().parents[1]


def synthetic_bars(rows=64, seed=7):
    """Минутные свечи с положительными ценами — вход для compute_features_final."""
    rng = np.random.default_rng(seed)
    start = int(pd.Timestamp("2026-10-01", tz="UTC").value // 1_000_000)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, rows)))
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.0005, rows)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.0005, rows)))
    open_ = low + (high - low) * rng.random(rows)
    return pd.DataFrame({
        "timestamp": start + np.arange(rows) * MINUTE_MS,
        "open": open_, "high": high, "low": low, "close": close,
        "volume": rng.uniform(1.0, 100.0, rows),
    })


class TrainLightGBMChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT / "configs/lightgbm_config.json")
        cls.final = list(cls.config["feature_selection"]["final_12"])
        cls.features, cls.feature_43 = extract_features(
            ROOT / "notebooks/Classic_ML_descision_2.ipynb", cls.final)

    def test_final_order_matches_delivered_bundle(self):
        delivered = json.loads((ROOT / "deployment/lightgbm/FEATURE_COLS_FINAL.json")
                               .read_text(encoding="utf-8"))
        self.assertEqual(self.final, delivered)

    def test_selection_chain_43_33_30_12(self):
        cols_33, cols_30 = validate_selection(self.config["feature_selection"], self.feature_43)
        self.assertEqual(len(self.feature_43), 43)
        self.assertEqual(len(cols_33), 33)
        self.assertEqual(len(cols_30), 30)
        self.assertTrue(set(self.final) <= set(cols_30))
        with self.assertRaises(ValueError):
            bad = dict(self.config["feature_selection"])
            bad["final_12"] = self.final[:-1] + ["hour_sin"]  # календарный признак вне 30
            validate_selection(bad, self.feature_43)

    def test_extracted_features_compute_final_vector(self):
        vector = np.asarray(self.features["compute_features_final"](synthetic_bars(64)))
        self.assertEqual(vector.shape, (12,))
        self.assertEqual(vector.dtype, np.float32)
        self.assertTrue(np.isfinite(vector).all())

    def test_build_windows_counts_and_gap_handling(self):
        start = int(pd.Timestamp("2026-10-01", tz="UTC").value // 1_000_000)
        stamps = [start + i * MINUTE_MS for i in range(200) if i != 100]
        frame = pd.DataFrame({
            "symbol": "TEST", "timestamp": stamps,
            "is_labeled": [True] * len(stamps), "label": [0] * len(stamps),
            "label_available_at": [t + 11 * MINUTE_MS for t in stamps],
        })
        windows = build_windows(frame, "train")
        # Сегменты 100 и 99 баров: (100−65+1) + (99−65+1) = 36 + 35 = 71 окон.
        self.assertEqual(len(windows), 71)
        self.assertEqual(int(windows["end_idx"].iloc[0]), 63)
        self.assertEqual(int((windows["target_ts"] - windows["window_end_ts"]).iloc[0]), MINUTE_MS)
        # Разрыв между сегментами не даёт окон через него: после пересчёта
        # позиций последний доступный end_idx — 197 (был 199-й бар, минус пропуск).
        self.assertEqual(int(windows["end_idx"].max()), 197)
        # Неразмеченная строка не даёт окно.
        frame.loc[frame["timestamp"] == start + 70 * MINUTE_MS, "is_labeled"] = False
        self.assertEqual(len(build_windows(frame, "train")), 70)

    def test_purge_embargo_boundaries(self):
        train_end = pd.Timestamp("2026-10-16", tz="UTC").value // 10**6
        val_end = pd.Timestamp("2026-10-23", tz="UTC").value // 10**6
        purge = 11 * MINUTE_MS
        embargo = 22 * MINUTE_MS
        cases = {
            "train": ([train_end - purge - 1, train_end - purge], 1),
            "val": ([train_end + embargo - 1, train_end + embargo,
                     val_end - purge - 1, val_end - purge], 2),
            "test": ([val_end + embargo - 1, val_end + embargo, val_end + 10 * 86_400_000], 2),
        }
        for split, (stamps, expected) in cases.items():
            frame = pd.DataFrame({"target_ts": stamps})
            kept = apply_purge_embargo(
                frame, split, train_end_ts=train_end, val_start_ts=train_end,
                val_end_ts=val_end, purge_ms=purge, embargo_ms=embargo)
            self.assertEqual(len(kept), expected, split)

    def test_existing_output_directory_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            out.mkdir()
            with self.assertRaises(FileExistsError):
                prepare_output(out)
            fresh = Path(tmp) / "fresh"
            self.assertEqual(prepare_output(fresh), fresh)
            self.assertFalse(fresh.exists())  # проверка не создаёт папку

    def test_validation_metrics_use_direction_classes(self):
        metrics = val_metrics([-1, -1, 0, 1], [-1, 0, 0, 0], (-1, 0, 1))
        self.assertEqual(metrics["confusion_matrix_rows_true_cols_pred"],
                         [[1, 1, 0], [0, 1, 0], [0, 1, 0]])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 7 / 18)
        self.assertEqual(metrics["per_class"]["BUY_HOLD"]["precision"], 0.0)


if __name__ == "__main__":
    unittest.main()
