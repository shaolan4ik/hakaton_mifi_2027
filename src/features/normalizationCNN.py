import json
from pathlib import Path

import numpy as np


MINUTE_MS = 60_000
OHLCV = ("open", "high", "low", "close", "volume")


class SymbolNormalizer:
    def __init__(self, mode="robust", use_rd=False, epsilon=1e-8,
                 new_symbol_warmup_minutes=1440):
        if mode not in ("robust", "relative_robust"):
            raise ValueError(f"Unknown normalization mode: {mode}")
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be positive and finite")
        if new_symbol_warmup_minutes < 1:
            raise ValueError("Warmup must be positive")

        self.mode = mode
        self.use_rd = use_rd
        self.epsilon = float(epsilon)
        self.new_symbol_warmup_minutes = int(new_symbol_warmup_minutes)
        self.feature_columns = ("rd_value", *OHLCV) if use_rd else OHLCV
        self.stats = {}                                                        # Параметры нормализации по инструментам

    def _validate_values(self, values):
        x = np.asarray(values, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.feature_columns) or len(x) == 0:
            raise ValueError("Invalid feature matrix shape")
        if not np.isfinite(x).all():
            raise ValueError("Non-finite feature values")
        return x

    @staticmethod
    def _validate_timestamps(timestamps, size):
        ts = np.asarray(timestamps, dtype=np.int64)
        if ts.shape != (size,) or np.any(np.diff(ts) <= 0):
            raise ValueError("Invalid timestamp sequence")
        if np.any(ts % MINUTE_MS != 0):
            raise ValueError("Timestamps must be aligned to minute boundaries")
        return ts

    def _prepare(self, x, timestamps=None):
        if self.mode == "robust":
            return x

        out = x.copy()
        i = int(self.use_rd)                                                   # Смещение начала OHLCV при наличии RD
        prev_close = x[:, i].copy()                                            # Цена открытия при отсутствии предыдущей свечи
        prev_close[1:] = x[:-1, i + 3]
        reset = np.zeros(len(x), dtype=bool)
        reset[0] = True
        if timestamps is not None:
            reset[1:] = np.diff(timestamps) != MINUTE_MS                       # Начала непрерывных участков
        prev_close[reset] = x[reset, i]
        if np.any(prev_close <= 0):
            raise ValueError("Relative normalization requires positive prices")
        if np.any(x[:, i + 4] < 0):
            raise ValueError("Negative volume")

        out[:, i:i + 4] = x[:, i:i + 4] / prev_close[:, None] - 1              # OHLC / prev_close - 1
        out[:, i + 4] = np.log1p(x[:, i + 4])                                  # Логарифмирование объема
        if self.use_rd:
            out[1:, 0] = x[1:, 0] - x[:-1, 0]                                  # Изменение RD между соседними свечами
            out[reset, 0] = 0.0
        return out

    def _fit(self, symbol, x, ts, source):
        if symbol in self.stats:
            raise ValueError(f"Scaler already fitted: {symbol}")
        prepared = self._prepare(x, ts)
        q25, median, q75 = np.quantile(prepared, [0.25, 0.5, 0.75], axis=0)
        iqr = q75 - q25                                                        # Межквартильный размах
        small = iqr <= self.epsilon                                            # Признаки с нулевым или малым размахом
        fallback = np.abs(median)
        fallback = np.where(fallback > self.epsilon, fallback, 1.0)
        scale = np.where(small, fallback, iqr)                                 # Защита от деления на малый размах
        self.stats[symbol] = {
            "median": median.tolist(),
            "scale": scale.tolist(),
            "fallback_columns": [name for name, flag in
                                 zip(self.feature_columns, small) if flag],
            "source": source,
            "n_rows": len(x),
            "first_timestamp": int(ts[0]),
            "last_timestamp": int(ts[-1])
        }

    def fit_train_symbol(self, symbol, values, timestamps):
                                                                               # Вызывается только для строк train, до формирования выборок
        x = self._validate_values(values)
        ts = self._validate_timestamps(timestamps, len(x))
        self._fit(str(symbol), x, ts, "train")

    def fit_new_symbol(self, symbol, values, timestamps):
                                                                               # Однократная калибровка по непрерывной истории нового инструмента
        x = self._validate_values(values)
        ts = self._validate_timestamps(timestamps, len(x))
        if len(x) != self.new_symbol_warmup_minutes:
            raise ValueError("Invalid warmup length")
        if np.any(np.diff(ts) != MINUTE_MS):
            raise ValueError("Gap in warmup history")
        self._fit(str(symbol), x, ts, "warmup")

    def transform_window(self, symbol, values, window_end_timestamp=None):
        symbol = str(symbol)
        if symbol not in self.stats:
            raise KeyError(f"No scaler for symbol: {symbol}")
        p = self.stats[symbol]
        if p["source"] == "warmup":
            if (window_end_timestamp is None or
                    window_end_timestamp <= p["last_timestamp"]):
                raise ValueError("Window must end after calibration")

        x = self._validate_values(values)
                                                                               # Вызывающая сторона проверяет непрерывность входного окна
        x = self._prepare(x)
        median = np.asarray(p["median"], dtype=np.float64)
        scale = np.asarray(p["scale"], dtype=np.float64)
        out = ((x - median) / scale).astype(np.float32)                        # (x - median) / scale
        if not np.isfinite(out).all():
            raise ValueError("Non-finite normalized features")
        return out

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "mode": self.mode,
            "use_rd": self.use_rd,
            "epsilon": self.epsilon,
            "new_symbol_warmup_minutes": self.new_symbol_warmup_minutes,
            "feature_columns": list(self.feature_columns),
            "symbols": self.stats
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=4, allow_nan=False)

    @classmethod
    def load(cls, path):
        with Path(path).open(encoding="utf-8") as f:
            payload = json.load(f)
        if payload["version"] != 1:
            raise ValueError("Unknown scaler version")
        obj = cls(payload["mode"], payload["use_rd"], payload["epsilon"],
                  payload["new_symbol_warmup_minutes"])
        if list(obj.feature_columns) != payload["feature_columns"]:
            raise ValueError("Feature columns mismatch")
        obj.stats = payload["symbols"]
        return obj
