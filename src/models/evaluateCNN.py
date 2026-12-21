# Независимая оценка сохраненных весов CNN: классы, временные состояния, покрытие и задержка.
import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.datasetCNN import (
    DatasetCNN, read_candles, combined_paths, combined_path, symbol_from_path,
)
from src.features.normalizationCNN import SymbolNormalizer
from src.models.modelCNN import build_model, resolve_device
from src.models.trainCNN import (
    make_loader, metrics_from_confusion, majority_baseline, dataset_summary, save_json,
)


ROOT = Path(__file__).resolve().parents[2]                                     # Корень репозитория.
MINUTE_MS = 60_000                                                             # Длительность минутной свечи в мс.
DAY_MS = 1440 * MINUTE_MS                                                      # Длительность суток UTC в мс.
CLASS_VALUES = np.asarray([-1, 0, 1], dtype=np.int64)                          # Порядок классов CNN.
K = len(CLASS_VALUES)                                                          # Число классов.


# Параметры запуска отдельной оценки уже обученной модели.
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)                            # Папка с config.json, normalization.json и model.pt.
    parser.add_argument("--split", choices=("val", "test"), default="val")     # Test только при явном запросе.
    parser.add_argument("--device", default="cpu")                            # Устройство основного прохода по выборке.
    parser.add_argument("--switch-tolerance-minutes", type=int, default=3)     # Допуск сопоставления смен состояний.
    parser.add_argument("--confidence-threshold", type=float, default=0.6)     # Порог диагностической низкой уверенности.
    parser.add_argument("--latency-repeats", type=int, default=200)            # Число измерений CPU-инференса.
    parser.add_argument("--save-predictions", action="store_true")             # Дополнительно сохранить все прогнозы с вероятностями.
    parser.add_argument("--output-name", default=None)                         # Имя отдельной папки отчета.
    parser.add_argument("--progress-every", type=int, default=500)             # Частота печати прогресса в батчах.
    args = parser.parse_args()

    if args.switch_tolerance_minutes < 0 or not 0 <= args.confidence_threshold <= 1:
        parser.error("Invalid switch tolerance or confidence threshold")
    if args.latency_repeats < 1 or args.progress_every < 1:
        parser.error("latency-repeats and progress-every must be positive")
    return args


# Чтение JSON с параметрами и результатами ранее завершенного обучения.
def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


# Однократная загрузка сохраненных весов на выбранное устройство в режиме инференса.
def load_model(config, path, device):
    model = build_model(config)                                                # Архитектура из сохраненной конфигурации эксперимента.
    state = torch.load(path, map_location="cpu", weights_only=True)            # Только state_dict, исходное устройство не важно.
    model.load_state_dict(state, strict=True)                                  # Проверка полного совпадения имен и размеров параметров.
    model.to(device)
    model.eval()                                                               # Выключение Dropout и переход в режим оценки.
    return model


# Предсказание вероятностей для всей выборки в порядке блоков Dataset, без перемешивания.
def predict_all(model, dataset, config, device, progress_every):
    loader = make_loader(dataset, config, device, shuffle=False)               # Точно тот же порядок, что у индексов Dataset.
    probabilities = np.empty((len(dataset), K), dtype=np.float32)              # Вероятности всех окон, форма (N, 3).
    expected_y = np.concatenate([block.targets for block in dataset.blocks])   # Истинные индексы классов в порядке Dataset.
    offset = 0                                                                 # Текущая граница заполненной части массива вероятностей.
    begin = time.perf_counter()                                                # Начало замера всего батчевого прохода.
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)             # Сумма невзвешенных потерь по всем примерам.

    with torch.inference_mode():
        for step, (x, y) in enumerate(loader, 1):
            # Входной батч (B, C, W).
            x = x.to(device, dtype=torch.float32, non_blocking=device.type == "cuda")
            logits = model(x)                                                  # Ненормированные оценки классов (B, K).
            # CrossEntropy вычисляется из логитов для устойчивости при малых вероятностях.
            loss_sum += torch.nn.functional.cross_entropy(logits, y.to(device), reduction="sum")
            probs = torch.softmax(logits, dim=1).cpu().numpy()                 # Вероятности классов (B, K) на CPU.
            stop = offset + len(probs)                                         # Исключающий конец текущего батча в общем массиве.
            if not np.array_equal(y.numpy(), expected_y[offset:stop]):
                raise RuntimeError("Dataset order mismatch during evaluation")
            if not np.isfinite(probs).all():
                raise RuntimeError("Non-finite prediction probabilities")
            probabilities[offset:stop] = probs
            offset = stop
            if step == 1 or step % progress_every == 0 or step == len(loader):
                print(f"Оценка: {step}/{len(loader)} батчей, {offset:,} окон", flush=True)

    if offset != len(dataset):
        raise RuntimeError("Incomplete predictions")

    loss = float(loss_sum.item() / offset)                                     # Средняя невзвешенная потеря всей выборки.
    if not np.isfinite(loss):
        raise RuntimeError("Non-finite evaluation loss")
    return probabilities, time.perf_counter() - begin, loss


# Матрица ошибок из индексов истинных и предсказанных классов.
def confusion_of(y, pred):
    pair = y.astype(np.int64) * K + pred.astype(np.int64)                      # Код пары: true_idx * K + pred_idx.
    return np.bincount(pair, minlength=K * K).reshape(K, K)                    # Частоты всех пар, форма (3, 3).


# Безопасное отношение, None означает отсутствие знаменателя.
def ratio(n, d):
    return float(n / d) if d else None


# Описание распределения наблюдаемых длительностей или задержек без округления.
def describe(values):
    x = np.asarray(values, dtype=np.float64)                                   # Вектор значений в минутах.
    if not len(x):
        return {"count": 0, "mean": None, "median": None, "p95": None}
    return {
        "count": len(x),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p95": float(np.quantile(x, 0.95)),
    }


# Сбор длительностей последовательных состояний одного инструмента с учетом разрывов.
# Серии, обрезанные началом, концом или разрывом наблюдения, учитываются отдельно.
def collect_durations(states, adjacent, observed, completed):
    n = len(states)                                                            # Число оцененных точек данного инструмента.
    if not n:
        return

    cuts = np.flatnonzero((states[1:] != states[:-1]) | ~adjacent) + 1         # Границы серий состояния.
    starts = np.r_[0, cuts]                                                    # Индексы первых точек серий.
    stops = np.r_[cuts, n]                                                     # Исключающие концы серий.
    lengths = stops - starts                                                   # Наблюдаемая длительность в числе последовательных минут.
    values = states[starts]                                                    # Индекс класса каждой серии.

    # Завершенная серия ограничена настоящими сменами класса с обеих сторон, а не границей или разрывом.
    left_closed = (starts > 0) & adjacent[np.maximum(starts - 1, 0)] if n > 1 else np.zeros(len(starts), dtype=bool)
    right_closed = (stops < n) & adjacent[np.minimum(stops - 1, max(n - 2, 0))] if n > 1 else np.zeros(len(stops), dtype=bool)
    complete = left_closed & right_closed                                      # Маска полностью наблюдаемых серий.

    for i, label in enumerate(CLASS_VALUES):
        mask = values == i                                                     # Серии текущего класса.
        observed[int(label)].extend(lengths[mask].tolist())
        completed[int(label)].extend(lengths[mask & complete].tolist())


# Сбор смен класса внутри непрерывных участков. Код события содержит участок и пару классов.
def switch_groups(states, adjacent):
    indices = np.flatnonzero(adjacent & (states[1:] != states[:-1])) + 1       # Моменты смены класса.
    segment = np.cumsum(np.r_[True, ~adjacent]) - 1                            # Номер непрерывного участка для каждой точки.
    groups = defaultdict(list)                                                 # (участок, старый класс, новый класс) -> индексы событий.
    for i in indices:
        key = (int(segment[i]), int(states[i - 1]), int(states[i]))
        groups[key].append(int(i))
    return groups


# Хронологическое сопоставление событий одного типа внутри одного непрерывного участка.
# Каждое истинное и предсказанное событие используется не более одного раза.
# Допуск в минутах соответствует разности индексов только внутри непрерывного участка.
def match_switches(true_groups, pred_groups, tolerance):
    delays = []                                                                # Знаковые задержки: индекс прогноза - индекс истинной смены.
    for key, actual in true_groups.items():
        predicted = pred_groups.get(key, [])                                   # События с той же парой классов и в том же участке.
        i, j = 0, 0                                                            # Индексы очередных истинных и предсказанных событий.
        while i < len(actual) and j < len(predicted):
            delta = predicted[j] - actual[i]                                   # Сдвиг прогноза относительно истинной смены, минут.
            if delta < -tolerance:
                j += 1                                                         # Слишком ранний прогноз не подходит текущему и следующим истинным событиям.
            elif delta > tolerance:
                i += 1                                                         # Истинное событие пропущено, следующий прогноз слишком поздний.
            else:
                delays.append(delta)                                           # Первое допустимое соединение в хронологическом порядке.
                i += 1
                j += 1
    return delays


# Сводка частоты смен, ложных и пропущенных смен и задержек сопоставленных событий.
def switch_summary(n_true, n_pred, adjacent_minutes, delays, tolerance):
    matched = len(delays)                                                      # Число сопоставленных переходов.
    false = n_pred - matched                                                   # Несопоставленные предсказанные переходы.
    missed = n_true - matched                                                  # Истинные переходы без соответствующего прогноза.
    x = np.asarray(delays, dtype=np.int64)                                     # Знаковый сдвиг в минутах.
    return {
        "tolerance_minutes": tolerance,
        "adjacent_minutes": adjacent_minutes,
        "true_switches": n_true,
        "predicted_switches": n_pred,
        "true_switches_per_hour": ratio(n_true * 60, adjacent_minutes),
        "predicted_switches_per_hour": ratio(n_pred * 60, adjacent_minutes),
        "matched": matched,
        "false_switches": false,
        "false_switch_rate": ratio(false, n_pred),
        "false_switches_per_hour": ratio(false * 60, adjacent_minutes),
        "missed_switches": missed,
        "missed_switch_rate": ratio(missed, n_true),
        "signed_delay_minutes": describe(x),
        "absolute_delay_minutes": describe(np.abs(x)),
        "early": int(np.sum(x < 0)),
        "on_time": int(np.sum(x == 0)),
        "late": int(np.sum(x > 0)),
    }


# Сводка длительности состояний по классам и по всем наблюдаемым сериям.
def summarize_durations(observed, completed):
    result = {}
    for label in CLASS_VALUES:
        key = int(label)
        result[str(key)] = {
            "observed_minutes": describe(observed[key]),
            "completed_minutes": describe(completed[key]),
        }
    result["all"] = {
        "observed_minutes": describe([v for values in observed.values() for v in values]),
        "completed_minutes": describe([v for values in completed.values() for v in values]),
    }
    return result


# Преобразование метрик группы в компактную строку CSV для сравнения по дням и инструментам.
def group_row(name, key, cm):
    metrics = metrics_from_confusion(cm)
    row = {
        name: key,
        "windows": int(cm.sum()),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
    }
    for label in CLASS_VALUES:
        row[f"f1_{label}"] = metrics["per_class"][str(label)]["f1"]
        row[f"support_{label}"] = metrics["per_class"][str(label)]["support"]
    return row


# Оценка предсказанной последовательности по инструментам, дням и границам четырехчасовых баров.
def evaluate_sequences(dataset, probabilities, config, tolerance, threshold):
    total_cm = np.zeros((K, K), dtype=np.int64)                                # Общая матрица ошибок.
    day_cm = defaultdict(lambda: np.zeros((K, K), dtype=np.int64))             # Матрица ошибок по дате целевой свечи UTC.
    symbol_rows = []                                                           # Строки метрик по каждому инструменту.
    boundary_cm = {name: np.zeros((K, K), dtype=np.int64) for name in ("at_4h_boundary", "outside_4h_boundary")}

    observed_true, completed_true = defaultdict(list), defaultdict(list)       # Истинные серии состояний.
    observed_pred, completed_pred = defaultdict(list), defaultdict(list)       # Предсказанные серии состояний.
    exact_delays, tolerant_delays = [], []                                     # Задержки совпавших переходов при двух допусках.
    true_switches, pred_switches, adjacent_minutes = 0, 0, 0                   # Счетчики временных событий.
    forecast_ms = int(config["forecast_horizon"]) * MINUTE_MS                  # Сдвиг от последней входной до целевой свечи.
    offset = 0                                                                 # Начало прогноза текущего блока в общем массиве.

    for block in dataset.blocks:
        n = len(block.ends)                                                    # Число оцененных окон инструмента.
        probs = probabilities[offset:offset + n]                               # Вероятности именно этого инструмента.
        offset += n
        y = block.targets                                                      # Истинные индексы классов.
        pred = probs.argmax(axis=1).astype(np.uint8)                           # Предсказанный класс каждого окна.
        end_ts = block.timestamps[block.ends]                                  # Время открытия последней входной свечи.
        target_ts = end_ts + forecast_ms                                       # Время открытия прогнозируемой свечи.
        adjacent = np.diff(target_ts) == MINUTE_MS                             # Смены и длительности только между соседними минутами.
        cm = confusion_of(y, pred)                                             # Матрица ошибок текущего инструмента.
        total_cm += cm
        symbol_rows.append(group_row("symbol", block.symbol, cm))

        # Дневные метрики группируются по UTC-дате прогнозируемой точки, а не по дате начала входного окна.
        days = target_ts // DAY_MS
        for day in np.unique(days):
            mask = days == day
            day_cm[int(day)] += confusion_of(y[mask], pred[mask])

        # Граница старших баров проверяется по последней входной свече, на которой может измениться RD.
        at_boundary = end_ts % (4 * 60 * MINUTE_MS) == 0
        boundary_cm["at_4h_boundary"] += confusion_of(y[at_boundary], pred[at_boundary])
        boundary_cm["outside_4h_boundary"] += confusion_of(y[~at_boundary], pred[~at_boundary])

        # Временные метрики допустимы только по минутным последовательностям с шагом окна 1.
        if dataset.stride == 1:
            collect_durations(y, adjacent, observed_true, completed_true)
            collect_durations(pred, adjacent, observed_pred, completed_pred)
            actual = switch_groups(y, adjacent)                                # Истинные переходы данного инструмента.
            predicted = switch_groups(pred, adjacent)                          # Предсказанные переходы данного инструмента.
            true_switches += sum(map(len, actual.values()))
            pred_switches += sum(map(len, predicted.values()))
            adjacent_minutes += int(adjacent.sum())
            exact_delays.extend(match_switches(actual, predicted, 0))
            tolerant_delays.extend(match_switches(actual, predicted, tolerance))

    if offset != len(dataset):
        raise RuntimeError("Prediction length mismatch")

    daily_rows = [
        group_row("date_utc", datetime.fromtimestamp(day * 86400, timezone.utc).date().isoformat(), cm)
        for day, cm in sorted(day_cm.items())
    ]
    boundary_rows = [
        group_row("period", key, cm) for key, cm in boundary_cm.items() if cm.sum()
    ]

    max_prob = probabilities.max(axis=1)                                       # Максимальная вероятность по трем классам, оценка уверенности модели.
    confidence = {
        "threshold": threshold,
        "mean_max_probability": float(max_prob.mean()),
        "median_max_probability": float(np.median(max_prob)),
        "low_confidence_windows": int(np.sum(max_prob < threshold)),
        "low_confidence_fraction": float(np.mean(max_prob < threshold)),
    }

    time_metrics = None                                                        # При stride > 1 непрерывная минутная оценка не интерпретируется.
    if dataset.stride == 1:
        time_metrics = {
            "true_state_durations": summarize_durations(observed_true, completed_true),
            "predicted_state_durations": summarize_durations(observed_pred, completed_pred),
            "exact_switches": switch_summary(true_switches, pred_switches, adjacent_minutes, exact_delays, 0),
            "tolerant_switches": switch_summary(true_switches, pred_switches, adjacent_minutes, tolerant_delays, tolerance),
        }

    return metrics_from_confusion(total_cm), daily_rows, symbol_rows, boundary_rows, confidence, time_metrics


# Оценка офлайн-доступности окон независимо от наличия будущих меток.
# Для расчета готовности используется только история из 64 последовательных свечей.
def window_coverage(config, split, normalizer, dataset, symbols):
    paths = combined_paths(config, split)                                       # Единые файлы текущей выборки
    if symbols is not None:
        paths = [path for path in paths if symbol_from_path(path) in symbols]

    observed_rows, possible_windows, known_windows, unknown_rows = 0, 0, 0, 0
    w = int(config["window_size"])                                             # Необходимое число входных свечей.
    for path in paths:
        # Вектор времени открытия свечей одного инструмента.
        ts = pd.read_csv(path, usecols=["timestamp"])["timestamp"].to_numpy(dtype=np.int64)
        if np.any(np.diff(ts) <= 0) or np.any(ts % MINUTE_MS != 0):
            raise ValueError(f"Invalid timestamps: {path}")
        observed_rows += len(ts)                                               # Все фактически присутствующие свечи независимо от меток.
        cuts = np.flatnonzero(np.diff(ts) != MINUTE_MS) + 1                    # Границы непрерывных сегментов.
        lengths = np.diff(np.r_[0, cuts, len(ts)])                             # Число свечей в каждом сегменте.
        ready = int(np.maximum(lengths - w + 1, 0).sum())                      # Число входных окон при шаге 1.
        possible_windows += ready
        if symbol_from_path(path) in normalizer.stats:
            known_windows += ready
        else:
            unknown_rows += len(ts)

    return {
        "observed_candles": observed_rows,
        "symbols_in_raw": len(paths),
        "input_windows_available": possible_windows,
        "input_windows_known_symbols": known_windows,
        "unknown_symbol_candles": unknown_rows,
        "input_availability_fraction": ratio(possible_windows, observed_rows),
        "known_symbol_availability_fraction": ratio(known_windows, observed_rows),
        "candidates_before_label_filter_known_symbols": dataset.candidate_count,
        "evaluated_labeled_windows": len(dataset),
        "eligible_label_fraction_of_candidates": ratio(len(dataset), dataset.candidate_count),
    }


# Измерение задержки обработки одного реального окна на CPU, без чтения файла внутри замера.
# Включены нормализация, преобразование тензора, CNN, Softmax и выбор класса.
def benchmark_cpu(model, dataset, config, normalizer, repeats):
    block = dataset.blocks[0]                                                  # Первый доступный инструмент для измерения.
    e = int(block.ends[0])                                                     # Индекс последней входной свечи первого пригодного окна.
    raw_path = combined_path(config, dataset.split, block.symbol)
    ts, raw = read_candles(raw_path, normalizer.feature_columns)               # Исходные данные до нормализации.
    w = int(config["window_size"])
    raw_window = raw[e - w + 1:e + 1]                                          # Реальное ненормализованное окно (W, C).
    if not np.array_equal(ts, block.timestamps):
        raise RuntimeError("Raw timestamps differ from evaluated Dataset")

    model.to("cpu")
    model.eval()
    previous_threads = torch.get_num_threads()                                 # Исходная настройка потоков PyTorch.
    torch.set_num_threads(1)                                                   # Один поток для воспроизводимого измерения небольшого CNN.
    timings = []                                                               # Измерения времени в миллисекундах.

    try:
        with torch.inference_mode():
            for i in range(20 + repeats):
                begin = time.perf_counter()
                values = normalizer.transform_window(block.symbol, raw_window, int(ts[e]))
                # Форма (1, C, W).
                x = torch.from_numpy(np.ascontiguousarray(values.T)).unsqueeze(0)
                probs = torch.softmax(model(x), dim=1)                         # Вероятности трех классов.
                _ = int(probs.argmax(dim=1).item())                            # Получение результата на CPU.
                duration = (time.perf_counter() - begin) * 1000                # Секунды -> миллисекунды.
                if i >= 20:
                    timings.append(duration)                                   # Первые 20 запусков не входят в оценку прогретого CPU.
    finally:
        torch.set_num_threads(previous_threads)

    return {
        "device": "cpu",
        "torch_threads": 1,
        "symbol": block.symbol,
        "warmup_runs": 20,
        "repeats": repeats,
        "mean_ms": float(np.mean(timings)),
        "p50_ms": float(np.quantile(timings, 0.50)),
        "p95_ms": float(np.quantile(timings, 0.95)),
        "max_ms": float(np.max(timings)),
    }


# Опциональная выгрузка последовательности прогнозов для последующего анализа и сравнения моделей.
def save_predictions(path, dataset, probabilities, config):
    import gzip
    w = int(config["window_size"])                                             # Число входных свечей окна.
    h = int(config["forecast_horizon"])                                        # Горизонт прогноза в минутах.
    H = int(config["label_horizon"])                                           # Горизонт исходной метки в минутах.
    offset = 0                                                                 # Начало блока в массиве вероятностей.
    with gzip.open(path, "wt", encoding="utf-8", newline="") as file:
        for block in dataset.blocks:
            n = len(block.ends)
            probs = probabilities[offset:offset + n]
            window_end = block.timestamps[block.ends]                          # Открытие последней входной свечи.
            target = window_end + h * MINUTE_MS                                # Открытие прогнозируемой свечи.
            label_ts = window_end + dataset.label_offset * MINUTE_MS            # Та же строка y, что при формировании Dataset.
            df = pd.DataFrame({
                "symbol": block.symbol,
                "window_start_timestamp": block.timestamps[block.ends - w + 1],
                "window_end_timestamp": window_end,
                "nominal_prediction_timestamp": window_end + MINUTE_MS,
                "target_timestamp": target,
                "label_timestamp": label_ts,
                "label_available_at": label_ts + (H + 1) * MINUTE_MS,
                "true_label": CLASS_VALUES[block.targets],
                "predicted_label": CLASS_VALUES[probs.argmax(axis=1)],
                "prob_down": probs[:, 0],
                "prob_neutral": probs[:, 1],
                "prob_up": probs[:, 2],
            })
            df.to_csv(file, index=False, header=offset == 0, lineterminator="\n")
            offset += n


# Основная процедура оценки одного сохраненного эксперимента.
def main():
    args = parse_args()
    run_dir = (ROOT / args.run_dir).resolve()                                  # Папка исходных неизменяемых артефактов эксперимента.
    config = read_json(run_dir / "config.json")                                # Точная конфигурация обучения.
    train_report = read_json(run_dir / "metrics.json")                         # Итоги обучения и распределение классов train.
    normalizer = SymbolNormalizer.load(run_dir / "normalization.json")         # Коэффициенты из train, без повторного fit.
    selected = config.get("experiment", {}).get("selected_symbols")
    symbols = set(selected) if selected is not None else None                  # Тот же набор инструментов для пилотного эксперимента.

    output_name = args.output_name or f"evaluation_{args.split}"
    if not output_name or output_name in (".", "..") or "/" in output_name or "\\" in output_name:
        raise ValueError("output-name must be a directory name, not a path")
    output = run_dir / output_name                                             # Отдельная папка подробной оценки, не перезаписывает итоги обучения.
    if output.exists():
        raise FileExistsError(output)

    device = resolve_device(args.device)
    model = load_model(config, run_dir / "model.pt", device)                   # Лучшие сохраненные веса по validation.
    print("Устройство:", device)
    print("Выборка:", args.split)
    dataset = DatasetCNN(config, args.split, normalizer, symbols)              # Хронологически упорядоченные окна и метки.
    print("Окон:", f"{len(dataset):,}", "| инструментов:", len(dataset.blocks))

    # Вероятности, время полного батчевого прохода и средняя CrossEntropyLoss.
    probabilities, seconds, loss = predict_all(model, dataset, config, device, args.progress_every)
    metrics, daily, by_symbol, boundaries, confidence, temporal = evaluate_sequences(
        dataset, probabilities, config, args.switch_tolerance_minutes, args.confidence_threshold
    )

    metrics["loss"] = loss                                                     # Невзвешенная CrossEntropyLoss на всех оцененных окнах.
    # Majority использует частоты train, а не классы текущей оценочной выборки.
    train_counts = [train_report["train_dataset"]["class_counts"][str(label)] for label in CLASS_VALUES]
    baseline = majority_baseline(train_counts, dataset.class_counts)
    coverage = window_coverage(config, args.split, normalizer, dataset, symbols)
    print("Измерение задержки инференса на CPU...", flush=True)
    latency = benchmark_cpu(model, dataset, config, normalizer, args.latency_repeats)

    report = {
        "split": args.split,
        "model_best_epoch": train_report["best_epoch"],
        "configuration": config,
        # Для старого эксперимента labels_dir указывает на актуальный единый E.
        "evaluation_data_dir": config["labels_dir"] if "labels_dir" in config else config["data_dir"],
        "evaluation_dataset_format": "variant_e_expanded",
        "dataset": dataset_summary(dataset),
        "metrics": metrics,
        "majority_baseline": baseline,
        "by_4h_boundary": boundaries,
        "confidence": confidence,
        "time_metrics": temporal,
        "offline_coverage": coverage,
        "prediction_pass_seconds": seconds,
        "prediction_device": str(device),
        "cpu_latency": latency,
        "method": {
            "class_order": CLASS_VALUES.tolist(),
            "switch_matching": "same_from_to_class, same symbol and continuous segment, chronological one-to-one",
            "switch_tolerance_minutes": args.switch_tolerance_minutes,
            "signed_delay": "predicted target timestamp minus true target timestamp, minutes",
            "duration": "observed consecutive one-minute states; completed series exclude segment boundaries",
            "dates": "UTC date of target timestamp",
            "boundary": "last input candle opening timestamp exactly on a four-hour UTC boundary",
            "confidence_threshold": "diagnostic only; no prediction suppressed",
            "coverage": "offline availability on existing candles, not live API WARMUP/stale/error rate",
            "latency": "CPU batch 1, normalization + forward + softmax + argmax, no disk or network after warmup",
        },
    }

    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "evaluation.json", report)
    pd.DataFrame(daily).to_csv(output / "by_day.csv", index=False)
    pd.DataFrame(by_symbol).to_csv(output / "by_symbol.csv", index=False)
    pd.DataFrame(boundaries).to_csv(output / "by_4h_boundary.csv", index=False)
    if args.save_predictions:
        save_predictions(output / "predictions.csv.gz", dataset, probabilities, config)

    print("Loss:", round(metrics["loss"], 6))
    print("Accuracy:", round(metrics["accuracy"], 6))
    print("Macro F1:", round(metrics["macro_f1"], 6))
    print("Balanced accuracy:", round(metrics["balanced_accuracy"], 6))
    print("Матрица ошибок:")
    print(np.asarray(metrics["confusion_matrix"]))
    print("CPU latency p50/p95, мс:", round(latency["p50_ms"], 4), round(latency["p95_ms"], 4))
    if temporal is not None:
        summary = temporal["tolerant_switches"]
        print("Ложные смены, доля:", summary["false_switch_rate"])
        print("Пропущенные смены, доля:", summary["missed_switch_rate"])
    print("Отчет:", output)


if __name__ == "__main__":
    main()
