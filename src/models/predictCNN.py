# CPU-инференс CNN для одного готового минутного окна, без доступа к разметке.
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.features.normalizationCNN import OHLCV, SymbolNormalizer
from src.models.modelCNN import build_model
from src.models.postprocessingCNN import StreamPostprocessor, stabilize_series


ROOT = Path(__file__).resolve().parents[2]                                      # Корень репозитория
DEFAULT_RUN_DIR = ROOT / "deployment/cnn65/no_rd"                             # Основная модель CNN65 без RD
MINUTE_MS = 60_000                                                              # Длительность минуты в мс
STALE_MINUTES = 15                                                              # Максимальный возраст последнего бара


# Исключение для недоступного прогноза, которое обрабатывает внешний сервис.
class PredictionUnavailable(Exception):
    def __init__(self, status, reason):
        self.status = status                                                    # WARMUP, STALE или ERROR
        self.reason = reason                                                    # Причина отсутствия прогноза
        super().__init__(f"{status}: {reason}")


# Выбор и проверка только необходимых входных полей одного окна.
def prepare_window(candles, symbol, feature_columns, window_size, as_of_ms):
    columns = tuple(feature_columns)                                            # Порядок каналов сохраненного нормализатора
    if columns not in (OHLCV, ("rd_value", *OHLCV)):
        raise PredictionUnavailable("ERROR", "Unsupported input columns")

    # Входом может быть DataFrame или список словарей исходных свечей.
    df = candles if isinstance(candles, pd.DataFrame) else pd.DataFrame(candles)
    if len(df) < window_size:
        raise PredictionUnavailable("WARMUP", "Not enough candles")
    if len(df) != window_size:
        raise PredictionUnavailable("ERROR", f"Expected exactly {window_size} candles")

    required = ["timestamp", "symbol", *columns]                                # Явный список разрешенных полей
    if not set(required).issubset(df.columns):
        raise PredictionUnavailable("ERROR", "Required input columns missing")
    data = df.loc[:, required]                                                  # Остальные поля не считываются как признаки
    if len(data.columns) != len(required):
        raise PredictionUnavailable("ERROR", "Duplicate required columns")
    if not data["symbol"].astype("string").eq(str(symbol)).fillna(False).all():
        raise PredictionUnavailable("ERROR", "Mixed or incorrect symbol")

    try:
        # float64 сохраняет все целые timestamp до 2**53 - 1 без потери точности.
        raw_ts = pd.to_numeric(data["timestamp"], errors="raise").to_numpy(dtype=np.float64)
        values = data.loc[:, list(columns)].to_numpy(dtype=np.float64)          # Матрица (W, C)
    except (ValueError, TypeError, OverflowError) as exc:
        raise PredictionUnavailable("ERROR", "Invalid numeric input") from exc

    if (not np.isfinite(raw_ts).all() or np.any(raw_ts < 0)
            or np.any(raw_ts > 2**53 - 1) or np.any(raw_ts != np.floor(raw_ts))):
        raise PredictionUnavailable("ERROR", "Invalid timestamp")
    ts = raw_ts.astype(np.int64)                                                # Timestamp открытия свечей в мс
    if np.any(ts % MINUTE_MS != 0) or np.any(np.diff(ts) <= 0):
        raise PredictionUnavailable("ERROR", "Invalid candle order or minute grid")
    if not np.isfinite(values).all():
        raise PredictionUnavailable("ERROR", "Non-finite input feature")

    last = int(ts[-1])                                                          # Время открытия последней свечи
    age = as_of_ms - last                                                       # Возраст последней свечи от времени открытия
    if age < MINUTE_MS:
        raise PredictionUnavailable("WARMUP", "Last candle has not reached nominal close")
    if age > STALE_MINUTES * MINUTE_MS:
        raise PredictionUnavailable("STALE", "Last candle is older than 15 minutes")
    # Разрыв в истории требует нового непрерывного окна.
    if np.any(np.diff(ts) != MINUTE_MS):
        raise PredictionUnavailable("WARMUP", "Gap inside input window")
    return ts, values


# Параметры постобработки из отдельного JSON или аргумента конструктора.
# Отсутствие файла означает исходный прогноз без стабилизации.
def load_postprocessing(directory, config=None):
    if config is None:
        path = directory / "postprocessing.json"                               # Настройки рядом с весами модели
        if not path.is_file():
            return {"method": "none", "parameter": None}
        config = path
    if not isinstance(config, dict):
        with Path(config).open(encoding="utf-8") as f:
            config = json.load(f)
    if not isinstance(config, dict) or set(config) != {"method", "parameter"}:
        raise ValueError("Expected postprocessing keys: method, parameter")
    if not isinstance(config["method"], str):
        raise ValueError("Invalid postprocessing method")
    if config["parameter"] is not None and (
            isinstance(config["parameter"], bool) or
            not isinstance(config["parameter"], (int, float))):
        raise ValueError("Invalid postprocessing parameter")
    return dict(config)


# Однократная загрузка модели и нормализатора, дальнейшие прогнозы на CPU.
class CNNPredictor:
    def __init__(self, run_dir=DEFAULT_RUN_DIR, postprocessing_config=None):
        directory = Path(run_dir)                                               # Папка конкретного обученного эксперимента
        with (directory / "config.json").open(encoding="utf-8") as f:
            self.config = json.load(f)
        self.normalizer = SymbolNormalizer.load(directory / "normalization.json")
        self.window_size = int(self.config["window_size"])                      # Длина входного окна
        self.horizon = int(self.config["forecast_horizon"])                     # Горизонт прогноза
        self.classes = tuple(int(c) for c in self.config["class_values"])         # Порядок классов модели
        self.feature_columns = self.normalizer.feature_columns                  # Каналы, использованные при обучении
        if (self.classes != (-1, 0, 1) or self.window_size < 1 or self.horizon < 1
                or self.normalizer.use_rd != self.config["use_rd"]
                or self.normalizer.mode != self.config["normalization"]["mode"]):
            raise ValueError("Model configuration and normalizer mismatch")
        expected_columns = ("rd_value", *OHLCV) if self.config["use_rd"] else OHLCV
        if self.feature_columns != expected_columns:
            raise ValueError("Unsupported feature order")

        self.postprocessing = load_postprocessing(directory, postprocessing_config)
        self.stream = StreamPostprocessor(**self.postprocessing)                # Независимые состояния инструментов

        self.device = torch.device("cpu")                                       # Инференс только на CPU, независимо от обучения
        self.model = build_model(self.config).to(self.device)                  # Архитектура из сохраненной конфигурации
        weights = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights, strict=True)                       # Проверка имен и размеров параметров
        self.model.eval()                                                      # Dropout отключен

    # Сброс истории при перезапуске потока или повторном воспроизведении.
    def reset(self, symbol=None):
        self.stream.reset(symbol)

    # Один прогноз по полностью готовому окну без меток и будущих свечей.
    # Для реального потока as_of_ms по умолчанию равен текущему времени UTC.
    # Для исторического воспроизведения задается время имитируемого запроса.
    @torch.inference_mode()
    def predict_window(self, symbol, candles, *, as_of_ms=None):
        now = time.time_ns() // 1_000_000 if as_of_ms is None else as_of_ms       # Время запроса в мс
        if isinstance(now, bool) or not isinstance(now, (int, np.integer)):
            raise PredictionUnavailable("ERROR", "as_of_ms must be integer milliseconds")
        now = int(now)
        symbol = str(symbol)
        ts, values = prepare_window(candles, symbol, self.feature_columns,
                                    self.window_size, now)
        if symbol not in self.normalizer.stats:
            raise PredictionUnavailable("WARMUP", "No normalization statistics for symbol")

        last = int(ts[-1])                                                       # Последний входной timestamp
        try:
            scaled = self.normalizer.transform_window(symbol, values, last)      # Нормализация коэффициентами train
        except (ValueError, KeyError) as exc:
            raise PredictionUnavailable("ERROR", str(exc)) from exc

        x = torch.from_numpy(np.ascontiguousarray(scaled.T)).unsqueeze(0)         # Тензор (1, C, W) на CPU
        logits = self.model(x)                                                   # Оценки трех классов
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()              # Вероятности классов в сохраненном порядке
        if not np.isfinite(probabilities).all():
            raise PredictionUnavailable("ERROR", "Non-finite model output")
        idx = int(np.argmax(probabilities))                                    # Индекс исходного класса по argmax
        raw_label = self.classes[idx]                                           # Исходный класс CNN
        try:
            label = self.stream.update(symbol, last, probabilities)            # Итоговый класс с учетом истории
        except ValueError as exc:
            raise PredictionUnavailable("ERROR", str(exc)) from exc
        final_idx = self.classes.index(label)                                  # Индекс итогового класса

        return {
            "status": "READY",
            "device": self.device.type,
            "symbol": symbol,
            "window_start": int(ts[0]),
            "window_end": last,
            "as_of_ms": now,
            "nominal_prediction_timestamp": last + MINUTE_MS,
            "target_timestamp": last + self.horizon * MINUTE_MS,
            "forecast_horizon": self.horizon,
            "label": label,                                                     # Класс после стабилизации
            "raw_label": raw_label,                                             # Исходный класс CNN
            "postprocessing": dict(self.postprocessing),
            "probabilities": {str(c): float(p) for c, p in zip(self.classes, probabilities)},
            # Все вероятности относятся к текущему выходу CNN, а не к стабилизатору.
            "confidence": float(probabilities[final_idx]),                     # Исходная вероятность итогового класса
            "raw_confidence": float(probabilities[idx]),                       # Максимальная исходная вероятность
        }


# Индексы готовых окон и выбор ограниченной хронологической последовательности.
def replay_ends(timestamps, window_size, count):
    ts = np.asarray(timestamps, dtype=np.int64)                                 # Время открытия всех свечей инструмента
    if np.any(ts % MINUTE_MS != 0) or np.any(np.diff(ts) <= 0):
        raise ValueError("Invalid candle order or minute grid")
    cuts = np.flatnonzero(np.diff(ts) != MINUTE_MS) + 1                         # Начала непрерывных сегментов
    bounds = np.r_[0, cuts, len(ts)]
    ranges = [np.arange(a + window_size - 1, b, dtype=np.int64)
              for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= window_size]
    if not ranges:
        raise ValueError("No consecutive input windows")
    ends = np.concatenate(ranges)                                               # Концы окон с полной непрерывной историей
    gaps = np.flatnonzero(np.diff(ts[ends]) != MINUTE_MS) + 1                    # Пропущенные минуты между готовыми прогнозами
    # При наличии разрыва выбираем последовательность вокруг него.
    size = min(count, len(ends))
    start = 0 if not len(gaps) else max(0, min(int(gaps[0]) - size // 2, len(ends) - size))
    return ends[start:start + size]


# Проверка того, что посторонние столбцы не меняют результат повторного запроса.
def audit_excluded_columns(predictor, symbol, window, replay_time, prediction):
    audit_window = window.copy()
    audit_window["signal_barrier"] = "ignored"
    audit_window["label"] = 999
    check = predictor.predict_window(symbol, audit_window, as_of_ms=replay_time)
    if check != prediction:
        raise RuntimeError("Unexpected influence of excluded columns")


# Историческое воспроизведение части потока без чтения меток.
# Сравнение с пакетной обработкой тех же исходных вероятностей и замер CPU.
def replay(predictor, symbol, df, count):
    ends = replay_ends(df["timestamp"].to_numpy(), predictor.window_size, count)
    predictor.reset()
    predictions, times = [], []                                                # Результаты и время одного запроса
    for e in ends:
        window = df.iloc[e - predictor.window_size + 1:e + 1]                  # Полное минутное окно
        replay_time = int(window["timestamp"].iloc[-1]) + MINUTE_MS            # Время номинального закрытия последней свечи
        begin = time.perf_counter_ns()
        prediction = predictor.predict_window(symbol, window, as_of_ms=replay_time)
        times.append((time.perf_counter_ns() - begin) / 1_000_000)              # Наносекунды -> миллисекунды
        predictions.append(prediction)

    probs = np.array([[p["probabilities"][str(c)] for c in predictor.classes]
                      for p in predictions], dtype=np.float64)                 # Исходные вероятности в порядке классов
    timestamps = np.array([p["window_end"] for p in predictions], dtype=np.int64)
    labels = np.array([p["label"] for p in predictions], dtype=np.int64)        # Итоговые потоковые классы
    raw = np.array([p["raw_label"] for p in predictions], dtype=np.int64)       # Исходные классы
    expected = np.array(predictor.classes)[
        stabilize_series(probs, timestamps, **predictor.postprocessing)
    ]
    if not np.array_equal(labels, expected):
        raise RuntimeError("Stream and batch postprocessing differ")

    # Повтор последнего запроса с запрещенными столбцами не продвигает историю.
    audit_excluded_columns(predictor, symbol, window, replay_time, predictions[-1])
    warmup = min(20, len(times) - 1)                                            # Число первых запросов вне замера
    latency = np.asarray(times[warmup:], dtype=np.float64)                       # Задержки после прогрева
    report = {
        "device": "cpu",
        "symbol": symbol,
        "postprocessing": predictor.postprocessing,
        "windows": len(predictions),
        "gaps_between_predictions": int(np.sum(np.diff(timestamps) != MINUTE_MS)),
        "changed_predictions": int(np.sum(labels != raw)),
        "stream_equals_batch_postprocessing": True,
        "excluded_column_audit": True,
        "latency_scope": "predict_window including input validation, normalization, CNN and postprocessing; excluding file read",
        "warmup_windows": warmup,
        "timed_windows": len(latency),
        "cpu_threads": torch.get_num_threads(),
        "latency_ms": {
            "mean": float(latency.mean()),
            "p50": float(np.quantile(latency, 0.50)),
            "p95": float(np.quantile(latency, 0.95)),
        },
    }
    return predictions[-1], report


# Проверочный исторический инференс на сохраненных весах без чтения меток.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))             # Основной комплект; другой через явный путь
    parser.add_argument("--symbol", default="0G")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--postprocessing-config", default=None)
    group.add_argument("--raw", action="store_true")
    parser.add_argument("--replay-windows", type=int, default=0)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()
    if args.replay_windows < 0:
        parser.error("replay-windows must be nonnegative")
    if args.report is not None and not args.replay_windows:
        parser.error("report requires replay-windows")
    report_path = ROOT / args.report if args.report is not None else None
    if report_path is not None and report_path.exists():
        raise FileExistsError(report_path)

    torch.set_num_threads(1)                                                     # Один CPU-поток для измерений
    # Явное отключение стабилизации имеет приоритет над файлом рядом с весами.
    override = {"method": "none", "parameter": None} if args.raw else (
        ROOT / args.postprocessing_config if args.postprocessing_config else None
    )
    predictor = CNNPredictor(ROOT / args.run_dir, override)
    path = ROOT / "data/processed/ready" / args.split / f"symbol={args.symbol}.csv.gz"
    columns = ["timestamp", "symbol", *predictor.feature_columns]               # Только разрешенные поля
    df = pd.read_csv(path, usecols=columns, dtype={"symbol": str})

    if args.replay_windows:
        prediction, report = replay(predictor, args.symbol, df, args.replay_windows)
        print(json.dumps(report, ensure_ascii=False, indent=4))
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with report_path.open("x", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=4)
    else:
        window = df.tail(predictor.window_size).copy()                           # Последнее входное окно
        if window.empty:
            raise ValueError(f"No candles: {path}")
        replay_time = int(window["timestamp"].iloc[-1]) + MINUTE_MS
        prediction = predictor.predict_window(args.symbol, window, as_of_ms=replay_time)
        audit_excluded_columns(predictor, args.symbol, window, replay_time, prediction)

    print(json.dumps(prediction, ensure_ascii=False, indent=4))
    print("CPU inference and excluded-column audit: OK")


if __name__ == "__main__":
    main()
