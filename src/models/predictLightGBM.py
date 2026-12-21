"""Inference for the supplied LightGBM bundle and its original 12 features."""
import importlib.util
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.normalizationCNN import OHLCV
from src.models.postprocessingCNN import StreamPostprocessor
from src.models.predictCNN import PredictionUnavailable, prepare_window


class LightGBMPredictor:
    def __init__(self, directory):
        directory = Path(directory)
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.window_size = self.config["window_size"]
        self.horizon = self.config["forecast_horizon"]
        self.classes = tuple(self.config["class_values"])
        self.feature_columns = OHLCV
        if (self.window_size != 64 or self.horizon != 1 or self.classes != (-1, 0, 1)
                or self.config["use_rd"] or self.config["label_alignment"] != "target_row"):
            raise ValueError("Unsupported LightGBM window or class contract")

        self.engineered_features = json.loads(
            (directory / "FEATURE_COLS_FINAL.json").read_text(encoding="utf-8"))
        spec = importlib.util.spec_from_file_location("lightgbm_bundle_features", directory / "features_final.py")
        features = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(features)
        if self.engineered_features != features.FEATURE_COLS_FINAL or len(self.engineered_features) != 12:
            raise ValueError("LightGBM feature order does not match the supplied extractor")
        self.compute_features = features.compute_features_final
        self.model = lgb.Booster(model_file=directory / "lgb_12_final.txt")
        if self.model.num_feature() != 12 or self.model.num_model_per_iteration() != 3:
            raise ValueError("Expected a 12-feature, three-class LightGBM model")
        if self.model.dump_model()["objective"].split()[0] != "multiclass":
            raise ValueError("Expected multiclass probabilities")
        # Relative features are calculated within each window. No CNN scaler is applied.
        self.normalizer = None
        self.postprocessing = {"method": "none", "parameter": None}
        self.stream = StreamPostprocessor(**self.postprocessing)

    def predict_window(self, symbol, candles, *, as_of_ms=None):
        now = time.time_ns() // 1_000_000 if as_of_ms is None else as_of_ms
        ts, values = prepare_window(candles, symbol, OHLCV, self.window_size, now)
        frame = pd.DataFrame(values, columns=OHLCV)
        frame.insert(0, "timestamp", ts)
        if np.any(values[:, :4] <= 0) or np.any(values[:, 4] < 0):
            raise PredictionUnavailable("ERROR", "Invalid OHLCV values")
        features = np.asarray(self.compute_features(frame), dtype=np.float32)
        if features.shape != (12,) or not np.isfinite(features).all():
            raise PredictionUnavailable("ERROR", "Invalid LightGBM features")
        probabilities = np.asarray(self.model.predict(features.reshape(1, -1), num_threads=1))
        if (probabilities.shape != (1, 3) or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or np.any(probabilities > 1)
                or not np.isclose(probabilities.sum(), 1.0)):
            raise PredictionUnavailable("ERROR", "Invalid LightGBM probabilities")
        probabilities = probabilities[0]
        label = self.stream.update(symbol, int(ts[-1]), probabilities)
        return {
            "label": label,
            "confidence": float(probabilities[self.classes.index(label)]),
            "probabilities": {str(c): float(p) for c, p in zip(self.classes, probabilities)},
            "target_timestamp": int(ts[-1]) + 60_000,
        }
