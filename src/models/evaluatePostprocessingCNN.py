# Сравнение каузальных способов стабилизации на validation без повторного обучения.
import argparse
import time
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.datasetCNN import DatasetCNN
from src.features.normalizationCNN import SymbolNormalizer
from src.models.modelCNN import resolve_device
from src.models.trainCNN import metrics_from_confusion, save_json
from src.models.evaluateCNN import (
    read_json, load_model, confusion_of, collect_durations, summarize_durations,
    switch_groups, match_switches, switch_summary,
)
from src.models.postprocessingCNN import stabilize_series


ROOT = Path(__file__).resolve().parents[2]                                      # Корень проекта
MINUTE_MS = 60_000                                                              # Минутный шаг

# Сравниваем отдельные методы, а не комбинации с большим числом настроек.
METHODS = (
    ("raw", "none", None),
    ("confirm_2", "confirm", 2),
    ("confirm_3", "confirm", 3),
    ("ema_025", "ema", 0.25),
    ("ema_050", "ema", 0.50),
    ("ema_075", "ema", 0.75),
    ("hysteresis_005", "hysteresis", 0.05),
    ("hysteresis_010", "hysteresis", 0.10),
    ("hysteresis_020", "hysteresis", 0.20),
)


# Все готовые входные окна известных инструментов, независимо от наличия метки.
# Неразмеченные прогнозы тоже входят в историю стабилизации, но не в метрики.
class ReadyWindows:
    def __init__(self, labeled):
        self.labeled = labeled                                                  # Исходный DatasetCNN с проверенными метками
        self.window_size = labeled.window_size                                  # Число входных свечей
        self.blocks = []                                                        # Блоки инструмента, готовых окон и меток
        self.offsets = [0]                                                       # Глобальные границы индексов готовых окон
        for block in labeled.blocks:
            ts = block.timestamps                                               # Все исходные свечи инструмента
            cuts = np.flatnonzero(np.diff(ts) != MINUTE_MS) + 1                      # Начала непрерывных сегментов
            bounds = np.r_[0, cuts, len(ts)]                                        # Границы всех сегментов
            # Только 64 непрерывные входные свечи; будущие данные не нужны.
            ranges = [np.arange(a + self.window_size - 1, b, dtype=np.int32)
                      for a, b in zip(bounds[:-1], bounds[1:])
                      if b - a >= self.window_size]
            ends = np.concatenate(ranges)                                       # Индексы всех готовых прогнозов
            positions = np.searchsorted(ends, block.ends)                       # Позиции размеченных окон в полной последовательности
            if np.any(positions >= len(ends)) or not np.array_equal(ends[positions], block.ends):
                raise RuntimeError(f"Labeled windows not found: {block.symbol}")
            self.blocks.append((block, ends, positions))
            self.offsets.append(self.offsets[-1] + len(ends))

    def __len__(self):
        return self.offsets[-1]

    # Выдача одного готового окна без целевой метки.
    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        k = bisect_right(self.offsets, index) - 1                               # Номер блока по глобальному индексу
        block, ends, _ = self.blocks[k]                                        # Инструмент и позиции готовых окон
        e = int(ends[index - self.offsets[k]])                                  # Последняя свеча запрошенного окна
        x = block.features[e - self.window_size + 1:e + 1]                     # Признаки (W, C)
        if self.labeled.normalizer.mode != "robust":
            x = self.labeled.normalizer.transform_window(
                block.symbol, x, int(block.timestamps[e])
            )
        return x.T                                                              # Формат модели (C, W)


# Один батчевый проход CNN для получения вероятностей всех готовых окон.
def predict_ready(model, dataset, config, device):
    batch_size = int(config["training"]["batch_size"])                          # Число окон в батче
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
    probabilities = np.empty((len(dataset), 3), dtype=np.float32)               # Все вероятности без дублирования для методов
    offset = 0                                                                 # Число уже записанных прогнозов
    begin = time.perf_counter()                                                # Начало замера времени
    with torch.inference_mode():
        for step, x in enumerate(loader, 1):
            x = x.to(device, dtype=torch.float32, non_blocking=device.type == "cuda")
            probs = torch.softmax(model(x), dim=1).cpu().numpy()                # Выход (B, 3)
            stop = offset + len(probs)                                         # Конец текущего батча
            probabilities[offset:stop] = probs
            offset = stop
            if step == 1 or step % 500 == 0 or step == len(loader):
                print(f"Инференс: {step}/{len(loader)} батчей, {offset:,} окон", flush=True)
    if offset != len(dataset) or not np.isfinite(probabilities).all():
        raise RuntimeError("Incomplete or invalid predictions")
    return probabilities, time.perf_counter() - begin


# Расчет общих метрик только на тех же размеченных окнах, что в evaluateCNN.
def evaluate_method(dataset, probabilities, method, parameter, tolerance):
    cm = np.zeros((3, 3), dtype=np.int64)                                       # Общая матрица ошибок
    observed, completed = defaultdict(list), defaultdict(list)                  # Длительности состояний прогноза
    exact_delays, tolerant_delays = [], []                                     # Задержки при точном и приближенном совпадении
    n_true, n_pred, adjacent_minutes = 0, 0, 0                                 # Истинные смены, прогнозы смен и смежные минуты
    for k, (block, ends, positions) in enumerate(dataset.blocks):
        probs = probabilities[dataset.offsets[k]:dataset.offsets[k + 1]]
        # Стабилизация по всем готовым окнам, до фильтрации по наличию метки.
        full_pred = stabilize_series(probs, block.timestamps[ends], method, parameter)
        pred = full_pred[positions]                                             # Только сопоставленные размеченные точки
        y = block.targets                                                       # Истинные классы исходного DatasetCNN
        cm += confusion_of(y, pred)

        # Тот же принцип временных метрик: смежные размеченные минуты.
        adjacent = np.diff(block.timestamps[block.ends]) == MINUTE_MS          # Минутный шаг между оцененными точками
        actual = switch_groups(y, adjacent)                                    # Истинные смены по инструменту
        predicted = switch_groups(pred, adjacent)                              # Предсказанные смены по инструменту
        n_true += sum(map(len, actual.values()))
        n_pred += sum(map(len, predicted.values()))
        adjacent_minutes += int(adjacent.sum())
        exact_delays.extend(match_switches(actual, predicted, 0))
        tolerant_delays.extend(match_switches(actual, predicted, tolerance))
        collect_durations(pred, adjacent, observed, completed)

    # Не заменяем вероятности искусственными one-hot: здесь оцениваются классы.
    result = {
        "metrics": metrics_from_confusion(cm),
        "exact_switches": switch_summary(n_true, n_pred, adjacent_minutes, exact_delays, 0),
        "tolerant_switches": switch_summary(n_true, n_pred, adjacent_minutes, tolerant_delays, tolerance),
        "predicted_state_durations": summarize_durations(observed, completed),
    }
    return result


# Компактная таблица для сравнения качества классификации и стабильности.
def summary_row(name, method, parameter, result):
    metrics = result["metrics"]
    switches = result["tolerant_switches"]
    return {
        "variant": name,
        "method": method,
        "parameter": parameter,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "predicted_switches": switches["predicted_switches"],
        "true_switches": switches["true_switches"],
        "false_switches": switches["false_switches"],
        "false_switch_rate": switches["false_switch_rate"],
        "false_switches_per_hour": switches["false_switches_per_hour"],
        "missed_switches": switches["missed_switches"],
        "missed_switch_rate": switches["missed_switch_rate"],
        "matched_switches": switches["matched"],
        "signed_delay_mean_minutes": switches["signed_delay_minutes"]["mean"],
        "absolute_delay_mean_minutes": switches["absolute_delay_minutes"]["mean"],
        "absolute_delay_p95_minutes": switches["absolute_delay_minutes"]["p95"],
        "predicted_duration_mean_minutes": result["predicted_state_durations"]["all"]["observed_minutes"]["mean"],
    }


# Изменение метрики в процентных пунктах, если она определена в обоих случаях.
def delta_pp(value, baseline):
    return None if value is None or baseline is None else 100 * (value - baseline)


# Представление доли без ошибки для случаев без смен состояний.
def format_rate(value):
    return "N/A" if value is None else f"{value:.4f}"


# Запуск только на validation; выбор параметров не использует test.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--switch-tolerance-minutes", type=int, default=3)
    parser.add_argument("--output-name", default="postprocessing_val")
    args = parser.parse_args()
    if args.switch_tolerance_minutes < 0:
        parser.error("Invalid tolerance")
    if (not args.output_name or args.output_name in (".", "..")
            or "/" in args.output_name or "\\" in args.output_name):
        parser.error("output-name must be a directory name")

    run_dir = (ROOT / args.run_dir).resolve()
    output = run_dir / args.output_name
    if output.exists():
        raise FileExistsError(output)
    config = read_json(run_dir / "config.json")
    if int(config["val_stride"]) != 1:
        raise ValueError("Postprocessing evaluation requires val_stride=1")
    normalizer = SymbolNormalizer.load(run_dir / "normalization.json")
    selected = config.get("experiment", {}).get("selected_symbols")
    symbols = set(selected) if selected is not None else None
    labeled = DatasetCNN(config, "val", normalizer, symbols)
    ready = ReadyWindows(labeled)
    device = resolve_device(args.device)
    model = load_model(config, run_dir / "model.pt", device)
    print(f"Устройство: {device}")
    print(f"Готовых прогнозов: {len(ready):,}; размеченных окон: {len(labeled):,}")

    if not len(labeled) or not len(ready):
        raise ValueError("No validation windows")

    probabilities, seconds = predict_ready(model, ready, config, device)
    print(f"Инференс завершен за {seconds:.1f} с")
    rows, results = [], {}
    for name, method, parameter in METHODS:
        start = time.perf_counter()
        result = evaluate_method(ready, probabilities, method, parameter,
                                 args.switch_tolerance_minutes)
        row = summary_row(name, method, parameter, result)
        rows.append(row)
        results[name] = {"method": method, "parameter": parameter,
                         "evaluation_seconds": time.perf_counter() - start, **result}
        print(f"{name}: macro F1={row['macro_f1']:.6f}, "
              f"ложные={format_rate(row['false_switch_rate'])}, "
              f"пропущенные={format_rate(row['missed_switch_rate'])}, "
              f"время={results[name]['evaluation_seconds']:.1f} с", flush=True)

    baseline = rows[0]
    for row in rows:
        row["macro_f1_delta_pp"] = delta_pp(row["macro_f1"], baseline["macro_f1"])
        row["false_switch_rate_delta_pp"] = delta_pp(row["false_switch_rate"], baseline["false_switch_rate"])
        row["missed_switch_rate_delta_pp"] = delta_pp(row["missed_switch_rate"], baseline["missed_switch_rate"])

    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
    save_json(output / "comparison.json", {
        "split": "val",
        "device": str(device),
        "run_dir": str(run_dir),
        "labeled_windows": len(labeled),
        "ready_windows": len(ready),
        "prediction_seconds": seconds,
        "switch_tolerance_minutes": args.switch_tolerance_minutes,
        "methods": results,
    })
    print(f"Результаты: {output}")


if __name__ == "__main__":
    main()
