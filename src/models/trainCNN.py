# Обучение CNN1D на train, выбор лучших весов по validation и сохранение артефактов.
import argparse
import csv
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.datasetCNN import (
    DatasetCNN, fit_train_normalizer, load_config, combined_paths, symbol_from_path,
)
from src.features.normalizationCNN import SymbolNormalizer
from src.models.modelCNN import build_model, resolve_device


ROOT = Path(__file__).resolve().parents[2]                                     # Корень репозитория.
CLASS_VALUES = (-1, 0, 1)                                                      # Порядок исходных меток соответствует индексам 0, 1, 2.
NUM_CLASSES = len(CLASS_VALUES)                                                # Число классов.


# Фиксация генераторов случайных чисел для воспроизводимого выбора окон и инициализации весов.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Получение параметров запуска и проверка конфигурации обучения.
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/cnn_config.json"))
    parser.add_argument("--device", default=None)                              # Необязательное переопределение устройства.
    parser.add_argument("--epochs", type=int, default=None)                    # Число эпох для конкретного запуска.
    parser.add_argument("--batch-size", type=int, default=None)                # Размер батча для конкретного запуска.
    parser.add_argument("--train-stride", type=int, default=None)              # Шаг окон train.
    parser.add_argument("--val-stride", type=int, default=None)                # Шаг окон validation.
    parser.add_argument("--max-symbols", type=int, default=None)               # Ограничение инструментов для пилота.
    parser.add_argument("--run-name", default=None)                            # Имя папки конкретного эксперимента.
    parser.add_argument("--progress-every", type=int, default=100)             # Частота вывода прогресса в батчах.
    args = parser.parse_args()                                                 # Аргументы командной строки.

    # Ограничения для необязательных числовых параметров запуска.
    for name in ("epochs", "batch_size", "train_stride", "val_stride", "max_symbols", "progress_every"):
        value = getattr(args, name)                                            # Текущее значение аргумента.
        if value is not None and value < 1:
            parser.error(f"{name} must be positive")

    return args


# Чтение общей конфигурации CNN и применение только явно заданных аргументов запуска.
def effective_config(args):
    config = load_config(args.config)                                          # Исходные параметры в JSON.
    training = config["training"]                                              # Подсловарь параметров обучения.

    for name in ("epochs", "batch_size", "device"):
        value = getattr(args, name)                                            # Значение аргумента, None означает использовать конфигурацию.
        if value is not None:
            training[name] = value

    for name in ("train_stride", "val_stride"):
        value = getattr(args, name)
        if value is not None:
            config[name] = value

    # Проверка настроек, влияющих на подготовку выборок и оптимизацию.
    if min(training["epochs"], training["batch_size"], config["train_stride"], config["val_stride"]) < 1:
        raise ValueError("Epochs, batch size and strides must be positive")
    if training["num_workers"] < 0 or training["patience"] < 1:
        raise ValueError("num_workers must be nonnegative and patience must be positive")
    if training["learning_rate"] <= 0 or training["weight_decay"] < 0:
        raise ValueError("Invalid learning_rate or weight_decay")
    if training["selection_metric"] != "macro_f1":
        raise ValueError("Only macro_f1 is supported for model selection")
    if list(config["class_values"]) != list(CLASS_VALUES):
        raise ValueError("Expected class_values [-1, 0, 1]")

    return config                                                              # Фактически использованная конфигурация.


# Сохранение JSON через временный файл, чтобы не оставлять неполную запись при ошибке.
def save_json(path, data):
    temp = path.with_name(path.name + ".tmp")                                  # Временный путь рядом с итоговым файлом.
    with temp.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4, allow_nan=False)
    temp.replace(path)                                                         # Замена итогового файла после завершения записи.


# Имя отдельного эксперимента с учетом горизонта, признаков, нормализации и весов классов.
def make_run_dir(config, args):
    rd = "rd" if config["use_rd"] else "no_rd"                                 # Признак наличия RD в имени эксперимента.
    # Имя по конфигурации: модель, версия, горизонт, RD, режим нормализации и веса классов.
    name = (
        f'{config["model_name"]}_{config["model_version"]}_h{config["forecast_horizon"]}'
        f'_{rd}_{config["normalization"]["mode"]}_{config["training"]["class_weights"]}'
    )
    if args.max_symbols is not None:
        name += f"_pilot{args.max_symbols}"                                    # Отдельное имя ограниченного эксперимента.
    if args.run_name is not None:
        name = args.run_name                                                   # Имя, явно заданное пользователем.

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Run name may contain letters, digits, underscore and hyphen")

    run_dir = ROOT / config["artifacts_dir"] / name                            # Папка артефактов данного эксперимента.
    run_dir.mkdir(parents=True, exist_ok=False)                                # Защита предыдущих результатов от перезаписи.
    return run_dir


# Определение набора первых N инструментов для пилотной проверки, без изменения исходных файлов.
def select_symbols(config, max_symbols):
    if max_symbols is None:
        return None                                                            # None означает использовать все доступные инструменты.

    paths = combined_paths(config, "train")                                     # Единые файлы train в стабильном порядке

    return {symbol_from_path(path) for path in paths[:max_symbols]}             # Один набор для нормализации, train и val.


# Создание DataLoader для DatasetCNN с перемешиванием только обучающих окон.
def make_loader(dataset, config, device, shuffle):
    p = config["training"]                                                     # Параметры формирования батчей.
    generator = torch.Generator().manual_seed(int(p["seed"]))                  # Генератор порядка выборки.
    return DataLoader(
        dataset,
        batch_size=int(p["batch_size"]),                                       # Максимальное число окон в батче.
        shuffle=shuffle,                                                       # Случайный порядок окон только для train.
        num_workers=int(p["num_workers"]),                                     # Число процессов загрузки; 0 - основной процесс.
        pin_memory=device.type == "cuda",                                      # Закрепление памяти CPU для ускорения копирования на GPU.
        drop_last=False,                                                       # Сохранение последнего неполного батча.
        generator=generator,                                                   # Генератор для воспроизводимого перемешивания.
    )


# Статистика Dataset для проверки фактического состава использованных окон.
def dataset_summary(dataset):
    counts = dataset.class_counts.astype(np.int64)                             # Число окон каждого класса.
    total = int(counts.sum())                                                  # Общее число допустимых примеров.
    return {
        "symbols": len(dataset.blocks),
        "symbol_names": [block.symbol for block in dataset.blocks],
        "candidates": dataset.candidate_count,
        "windows": total,
        "class_counts": {str(label): int(n) for label, n in zip(CLASS_VALUES, counts)},
        "class_percent": {str(label): float(n / total * 100) for label, n in zip(CLASS_VALUES, counts)},
        "skipped_new_symbols": dataset.skipped_new_symbols,
        "symbols_without_windows": dataset.symbols_without_windows,
    }


# Веса классов только по размеченным окнам train для компенсации дисбаланса.
def compute_class_weights(counts, mode):
    if mode == "none":
        return None                                                            # Одинаковый вес всех примеров.
    if mode not in ("balanced", "sqrt_balanced"):
        raise ValueError(f"Unknown class_weights mode: {mode}")

    counts = np.asarray(counts, dtype=np.float64)                              # Частота классов в обучающей выборке.
    if np.any(counts <= 0):
        raise ValueError("Cannot calculate class weights for absent classes")

    weights = counts.sum() / (len(counts) * counts)                            # Balanced: N / (K * n_i).
    if mode == "sqrt_balanced":
        weights = np.sqrt(weights)                                             # Более мягкая компенсация: sqrt(N / (K * n_i)).
    return weights.astype(np.float32)                                          # Веса классов для CrossEntropyLoss.


# Безопасное поэлементное деление: метрики для отсутствующих знаменателей принимают значение 0.
def safe_divide(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )


# Расчет метрик по матрице ошибок (строки - истинные классы, столбцы - предсказанные).
# Расчет по всей выборке, а не среднее значение метрики по отдельным батчам.
def metrics_from_confusion(confusion):
    cm = np.asarray(confusion, dtype=np.int64)                                 # Матрица ошибок (3, 3) в порядке -1, 0, 1.
    if cm.shape != (NUM_CLASSES, NUM_CLASSES) or np.any(cm < 0) or cm.sum() == 0:
        raise ValueError("Invalid confusion matrix")

    tp = np.diag(cm)                                                           # Число правильных ответов по каждому классу.
    actual = cm.sum(axis=1)                                                    # Число истинных примеров класса: TP + FN.
    predicted = cm.sum(axis=0)                                                 # Число предсказаний класса: TP + FP.
    precision = safe_divide(tp, predicted)                                     # Точность класса: TP / (TP + FP).
    recall = safe_divide(tp, actual)                                           # Полнота класса: TP / (TP + FN).
    f1 = safe_divide(2 * precision * recall, precision + recall)               # F1: гармоническое среднее.
    accuracy = float(tp.sum() / cm.sum())                                      # Доля всех правильных ответов.
    macro_f1 = float(f1.mean())                                                # Среднее F1 трех классов без весов.
    balanced_accuracy = float(recall.mean())                                   # Среднее recall трех классов без весов.

    per_class = {}                                                             # Метрики отдельно для каждого исходного класса.
    for i, label in enumerate(CLASS_VALUES):
        per_class[str(label)] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(actual[i]),
            "predicted": int(predicted[i]),
        }

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


# Majority baseline: постоянное предсказание наиболее частого класса в train, оценка на val.
def majority_baseline(train_counts, val_counts):
    majority_index = int(np.argmax(train_counts))                              # Индекс большинства по train, без доступа к val.
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)           # Матрица ошибок baseline.
    confusion[:, majority_index] = val_counts                                  # Все примеры предсказаны как один и тот же класс.
    result = metrics_from_confusion(confusion)                                 # Метрики на том же наборе окон validation.
    result["predicted_label"] = CLASS_VALUES[majority_index]
    return result


# Одна эпоха обучения или одна полная оценка выборки, в зависимости от наличия optimizer.
def run_epoch(model, loader, device, criterion, optimizer=None, progress_every=100):
    training = optimizer is not None                                           # При наличии оптимизатора выполняется обратный проход.
    model.train(training)                                                      # Train: Dropout включен, val: Dropout выключен.
    phase = "TRAIN" if training else "VAL"                                     # Название фазы для журнала.
    weights = criterion.weight                                                 # Веса классов loss, None для невзвешенной функции.
    non_blocking = device.type == "cuda"                                       # Асинхронное копирование при pinned memory.

    total_loss = torch.zeros((), dtype=torch.float64, device=device)           # Сумма взвешенных потерь примеров.
    total_weight = torch.zeros((), dtype=torch.float64, device=device)         # Сумма весов примеров в знаменателе.
    # Матрица ошибок на устройстве, строки - истина, столбцы - прогноз.
    confusion = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=device)
    seen = 0                                                                   # Счетчик обработанных окон.
    start_time = time.perf_counter()                                           # Начало измерения времени эпохи.

    # На validation граф градиентов не строится и веса модели не обновляются.
    with torch.set_grad_enabled(training):
        for step, (x, y) in enumerate(loader, start=1):
            # Формат x: (B, C, W), y: (B,), C - признаки, W - минуты, B - размер батча.
            x = x.to(device, dtype=torch.float32, non_blocking=non_blocking)   # Вход на CPU или GPU.
            y = y.to(device, dtype=torch.long, non_blocking=non_blocking)      # Индексы истинных классов.

            if training:
                optimizer.zero_grad(set_to_none=True)                          # Удаление градиентов прошлого батча.

            logits = model(x)                                                  # Оценки классов (B, 3) без Softmax.
            loss_sum = criterion(logits, y)                                    # Сумма -w_y * log(p_y) по батчу.
            denominator = y.numel() if weights is None else weights[y].sum()   # Число примеров или сумма весов.
            loss = loss_sum / denominator                                      # Средняя CrossEntropyLoss по весам примеров.

            if training:
                loss.backward()                                                # Градиенты функции потерь по параметрам сети.
                optimizer.step()                                               # Обновление весов методом AdamW.

            # Отсоединение от графа вычислений, чтобы не хранить графы предыдущих батчей.
            total_loss += loss_sum.detach()
            total_weight += denominator
            predicted = logits.detach().argmax(dim=1)                          # Индексы максимальных логитов, равнозначно argmax Softmax.
            flat_index = y * NUM_CLASSES + predicted                           # Индекс пары (истина, прогноз) в плоской матрице.
            counts = torch.bincount(flat_index, minlength=NUM_CLASSES ** 2)    # Частоты девяти пар классов.
            confusion += counts.reshape(NUM_CLASSES, NUM_CLASSES)              # Накопление матрицы ошибок всех батчей.
            seen += y.numel()                                                  # Число окон, обработанных с начала эпохи.

            # Вывод первой, каждой progress_every и последней итерации без печати каждого батча.
            if step == 1 or step % progress_every == 0 or step == len(loader):
                loss_value = float((total_loss / total_weight).item())         # Средняя потеря с учетом весов.
                if not np.isfinite(loss_value):
                    raise RuntimeError(f"Non-finite {phase} loss")
                elapsed = time.perf_counter() - start_time                     # Время обработки с начала эпохи.
                rate = seen / max(elapsed, 1e-9)                               # Окон в секунду.
                print(
                    f"  {phase} {step}/{len(loader)} | loss={loss_value:.6f} "
                    f"| окон/с={rate:,.0f} | время={elapsed:.1f} с",
                    flush=True,
                )

    matrix = confusion.cpu().numpy()                                           # Матрица ошибок всей выборки на CPU.
    metrics = metrics_from_confusion(matrix)                                   # Итоговые метрики, без усреднения по батчам.
    metrics["loss"] = float((total_loss / total_weight).item())                # Сумма потерь / сумма весов.
    metrics["windows"] = seen                                                  # Фактическое число обработанных окон.
    metrics["seconds"] = time.perf_counter() - start_time                      # Время полной эпохи или оценки.
    return metrics


# Сохранение лучших весов на CPU для переноса между GPU и CPU.
def save_weights(model, path):
    # Параметры и буферы модели.
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    temp = path.with_name(path.name + ".tmp")                                  # Временный путь к checkpoint.
    torch.save(state, temp)                                                    # Сохраняется state_dict, без объекта модели и оптимизатора.
    temp.replace(path)


# Сохранение истории завершенных эпох в CSV для сравнения экспериментов.
def save_history(path, history):
    if not history:
        return
    temp = path.with_name(path.name + ".tmp")                                  # Запись сначала во временный CSV.
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))             # Столбцы из записи первой эпохи.
        writer.writeheader()
        writer.writerows(history)
    temp.replace(path)


# Основная процедура: нормализация, Dataset, обучение и оценка исключительно на train/val.
def main():
    args = parse_args()                                                        # Настройки текущего запуска.
    config = effective_config(args)                                            # Конфигурация с фактически примененными параметрами.
    p = config["training"]                                                     # Параметры оптимизации, эпох и батчей.
    set_seed(int(p["seed"]))
    device = resolve_device(p["device"])                                       # Устройство CPU или CUDA.
    symbols = select_symbols(config, args.max_symbols)                         # Ограничение только для пилотного запуска.
    run_dir = make_run_dir(config, args)                                       # Новая папка артефактов без перезаписи прежних.

    # Эффективная конфигурация и список выбранных инструментов нужны для воспроизведения запуска.
    config["experiment"] = {
        "max_symbols": args.max_symbols,
        "selected_symbols": sorted(symbols) if symbols is not None else None,
        "resolved_device": str(device),
    }
    save_json(run_dir / "config.json", config)
    print("Устройство:", device)
    print("Артефакты:", run_dir)

    # Коэффициенты нормализации рассчитываются только по исходным свечам train.
    print("Расчет нормализации train...", flush=True)
    normalizer = fit_train_normalizer(config, symbols)                         # Медианы и масштабы по каждому инструменту.
    normalization_path = run_dir / "normalization.json"                        # Коэффициенты для обучения и инференса.
    normalizer.save(normalization_path)
    normalizer = SymbolNormalizer.load(normalization_path)                     # Работа с теми же коэффициентами, что будут доступны при инференсе.
    print("Нормализация сохранена:", len(normalizer.stats), "инструментов")

    # DatasetCNN индексирует окна без копирования всех пересекающихся окон в память.
    print("Подготовка train...", flush=True)
    train_dataset = DatasetCNN(config, "train", normalizer, symbols)           # Окна и метки train.
    print("Подготовка validation...", flush=True)
    val_dataset = DatasetCNN(config, "val", normalizer, symbols)               # Окна val с коэффициентами train.

    train_loader = make_loader(train_dataset, config, device, shuffle=True)    # Обучающие батчи в случайном порядке.
    val_loader = make_loader(val_dataset, config, device, shuffle=False)       # Батчи оценки в фиксированном порядке.

    print(f"TRAIN: {len(train_dataset):,} окон, {len(train_loader):,} батчей")
    print(f"VAL: {len(val_dataset):,} окон, {len(val_loader):,} батчей")
    print("Пропущено новых инструментов val:", val_dataset.skipped_new_symbols)

    # Веса по частотам train.
    weight_values = compute_class_weights(train_dataset.class_counts, p["class_weights"])
    weights = None if weight_values is None else torch.tensor(weight_values, device=device)
    train_criterion = nn.CrossEntropyLoss(weight=weights, reduction="sum")     # Потери train с выбранным балансом.
    val_criterion = nn.CrossEntropyLoss(reduction="sum")                       # Невзвешенные потери val для сравнения экспериментов.
    print("Веса классов:", weight_values)

    model = build_model(config).to(device)                                     # CNN с начальной инициализацией параметров.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(p["learning_rate"]),                                          # Скорость обновления весов.
        weight_decay=float(p["weight_decay"]),                                 # Коэффициент регуляризации весов AdamW.
    )                                                                          # AdamW: обновление весов и отдельная регуляризация weight_decay.

    # Метрики majority baseline не используют метки val для выбора класса.
    baseline = majority_baseline(train_dataset.class_counts, val_dataset.class_counts)
    print(f"Majority validation: accuracy={baseline['accuracy']:.6f}, macro_f1={baseline['macro_f1']:.6f}")

    # Отчет хранит фактический состав выборок, baseline и результаты лучших весов.
    report = {
        "status": "running",
        "model_name": config["model_name"],
        "device": str(device),
        "train_dataset": dataset_summary(train_dataset),
        "val_dataset": dataset_summary(val_dataset),
        "majority_baseline_val": baseline,
        "train_class_weights": None if weight_values is None else weight_values.tolist(),
        "selection_metric": "macro_f1",
        "best_epoch": None,
        "best_train": None,
        "best_val": None,
    }
    metrics_path = run_dir / "metrics.json"                                    # Метрики и статус эксперимента.
    history_path = run_dir / "history.csv"                                     # История завершенных эпох.
    model_path = run_dir / "model.pt"                                          # Лучшие веса CNN по macro F1 на validation.
    save_json(metrics_path, report)

    history = []                                                               # История завершенных эпох для построения графиков.
    best_f1 = -1.0                                                             # Начальная оценка ниже допустимого диапазона macro F1 [0, 1].
    no_improvement = 0                                                         # Число последовательных эпох без улучшения validation.
    start_time = time.perf_counter()                                           # Начало измерения времени обучения и оценки.
    final_status = "completed"                                                 # Статус при завершении заданного числа эпох.

    try:
        for epoch in range(1, int(p["epochs"]) + 1):
            print(f"\nЭпоха {epoch}/{p['epochs']}", flush=True)
            # Метрики train на обучающих батчах с активным Dropout и текущими весами.
            train_metrics = run_epoch(model, train_loader, device, train_criterion, optimizer, args.progress_every)
            # Метрики val на фиксированных весах после завершения эпохи и без Dropout.
            val_metrics = run_epoch(model, val_loader, device, val_criterion, progress_every=args.progress_every)

            score = val_metrics["macro_f1"]                                    # Критерий качества для выбора checkpoint.
            improved = score > best_f1                                         # Строгое улучшение относительно лучшей предыдущей эпохи.

            if improved:
                save_weights(model, model_path)                                # Сохранение только лучших весов.
                best_f1 = score
                no_improvement = 0
                report["best_epoch"] = epoch
                report["best_train"] = train_metrics
                report["best_val"] = val_metrics
            else:
                no_improvement += 1                                            # Накопление числа эпох без улучшения.

            # Сохраняются метрики каждого завершенного прохода по train и val.
            history.append({
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_accuracy": val_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "train_seconds": train_metrics["seconds"],
                "val_seconds": val_metrics["seconds"],
                "best_checkpoint": improved,
            })
            report["epochs_completed"] = len(history)
            save_history(history_path, history)
            save_json(metrics_path, report)

            print(
                f"Итог эпохи {epoch}: TRAIN loss={train_metrics['loss']:.6f}, "
                f"macro_f1={train_metrics['macro_f1']:.6f} | VAL loss={val_metrics['loss']:.6f}, "
                f"accuracy={val_metrics['accuracy']:.6f}, macro_f1={score:.6f}",
                flush=True,
            )
            if improved:
                print("Лучшие веса сохранены.")

            # Early stopping при patience подряд завершенных эпохах без улучшения macro F1.
            if no_improvement >= int(p["patience"]):
                final_status = "early_stopped"
                print("Ранняя остановка: macro F1 на validation не улучшился.")
                break

    except KeyboardInterrupt:
        final_status = "interrupted"                                           # При прерывании сохраняются артефакты завершенных эпох.
        print("\nОбучение прервано пользователем.")

    report["status"] = final_status
    report["epochs_completed"] = len(history)
    report["training_seconds"] = time.perf_counter() - start_time
    save_json(metrics_path, report)

    print("\nСтатус:", final_status)
    print("Лучшие веса эпохи:", report["best_epoch"])
    if report["best_val"] is not None:
        print("Лучший macro F1 validation:", round(report["best_val"]["macro_f1"], 6))
        print("Матрица ошибок (строки - истина, столбцы - прогноз):")
        print(np.asarray(report["best_val"]["confusion_matrix"]))
    else:
        print("Ни одной эпохи с полной оценкой validation не завершено.")
    print("Артефакты:", run_dir)


# Запуск обучения только при выполнении модуля как программы.
if __name__ == "__main__":
    main()
