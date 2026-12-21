"""Воспроизводимое обучение LightGBM@12, перенесённое из notebooks/Classic_ML_descision_2.ipynb.

Переносятся ячейки 3–4 (чтение размеченных CSV.GZ), 23 (окна 64+1),
25 (purge/embargo), 34/48 (сборка признаков по окнам) и 65 (обучение
LightGBM@12 с ранней остановкой по validation). Код трёх функций признаков
и список FEATURE_COLS_43 извлекаются из ноутбука через AST — тем же способом,
что в src/models/export_lightgbm.py, без копирования формул в этот файл.
Цепочка отбора 43 → 33 → 30 → 12 и гиперпараметры зафиксированы в
configs/lightgbm_config.json. CatBoost и подбор гиперпараметров не
воспроизводятся: переданный комплект получен до ячейки подбора (ячейка 69).

Запуск из корня проекта:
    python -m src.models.trainLightGBM --config configs/lightgbm_config.json
Каталог размеченных данных по умолчанию — data/processed/ready
(ожидаются подпапки train/val/test с symbol=<SYMBOL>.csv.gz); ключ --labels
задаёт другой каталог. Результат сохраняется в artifacts/gbm_train
(lgb_12_final.txt, config.json, metrics.json, generation-report.json);
существующая папка результата не перезаписывается. Ключ --export дополнительно
собирает комплект инференса через export_lightgbm в новую папку
(по умолчанию artifacts/gbm/inference_repro).
"""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MINUTE_MS = 60_000
FEATURE_FUNCTIONS = ("_window_features", "compute_features_symbol", "compute_features_final")
CLASS_NAMES = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path).resolve()


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    selection = config["feature_selection"]
    if len(selection["removed_43_to_33"]) != 10:
        raise ValueError("Ожидалось 10 removed-признаков (43 → 33)")
    if len(selection["calendar_columns"]) != 3:
        raise ValueError("Ожидалось 3 календарных признака")
    if len(selection["final_12"]) != 12 or len(set(selection["final_12"])) != 12:
        raise ValueError("Ожидалось 12 уникальных финальных признаков")
    return config


def validate_selection(selection, feature_43):
    """Проверяет цепочку 43 → 33 → 30 и вложенность финальных 12; возвращает списки 33 и 30."""
    removed = list(selection["removed_43_to_33"])
    calendar = list(selection["calendar_columns"])
    final = list(selection["final_12"])
    if not set(removed) <= set(feature_43) or len(set(removed)) != len(removed):
        raise ValueError("removed_43_to_33 должен входить в FEATURE_COLS_43 без повторов")
    cols_33 = [f for f in feature_43 if f not in removed]
    if len(cols_33) != 33:
        raise ValueError("Цепочка 43 → 33 нарушена")
    if not set(calendar) <= set(cols_33):
        raise ValueError("calendar_columns должен входить в 33 признака")
    cols_30 = [f for f in cols_33 if f not in calendar]
    if len(cols_30) != 30:
        raise ValueError("Цепочка 33 → 30 нарушена")
    if not set(final) <= set(cols_30):
        raise ValueError("Финальные 12 признаков должны входить в 30 без календаря")
    return cols_33, cols_30


def extract_features(notebook_path, final_columns):
    """Достаёт из ноутбука определения функций признаков и FEATURE_COLS_43 (AST).

    Возвращает (пространство имён модуля, FEATURE_COLS_43). Формулы не
    копируются: ноутбук остаётся единственным источником, как в export_lightgbm.
    """
    notebook = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    functions, all_columns = {}, None
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.FunctionDef) and node.name in FEATURE_FUNCTIONS:
                functions[node.name] = ast.unparse(node)
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "FEATURE_COLS_43" for t in node.targets):
                all_columns = ast.literal_eval(node.value)
    if len(functions) != len(FEATURE_FUNCTIONS) or all_columns is None:
        raise ValueError("В ноутбуке не найдены все определения признаков")
    if len(all_columns) != 43 or len(set(all_columns)) != 43:
        raise ValueError("FEATURE_COLS_43 ожидался из 43 уникальных имён")
    module = "\n\n".join([
        "import numpy as np\nimport pandas as pd\n"
        "from numpy.lib.stride_tricks import sliding_window_view",
        "WINDOW_SIZE = 64\nEPS = 1e-12\nSQRT10 = np.sqrt(10.0)",
        "FEATURE_COLS_43 = " + repr(all_columns),
        "FEATURE_COLS_FINAL = " + repr(list(final_columns)),
        *(functions[name] for name in FEATURE_FUNCTIONS),
    ]) + "\n"
    namespace = {}
    exec(compile(module, "features_from_notebook.py", "exec"), namespace)
    return namespace, all_columns


def load_split(labels_dir, split):
    """Читает symbol=*.csv.gz одного split; служебные колонки убираются, timestamp — int64."""
    frames = []
    for path in sorted(Path(labels_dir, split).rglob("symbol=*.csv.gz")):
        frame = pd.read_csv(path, compression="gzip")
        helpers = [c for c in ("_date", "_minute_of_day") if c in frame.columns]
        if helpers:
            frame = frame.drop(columns=helpers)
        frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="raise").astype("int64")
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"Нет размеченных файлов в {labels_dir}/{split}")
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def build_windows(df, split_name, *, window_size=64, target_offset=1,
                  minute_ms=MINUTE_MS, class_values=(-1, 0, 1)):
    """Окна из ячейки 23: window_size строк входа + target_offset-я строка метки.

    Требуются непрерывные сегменты (разность timestamp == minute_ms),
    is_labeled=True и метка из class_values.
    """
    rows = []
    df = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    for sym, g in df.groupby("symbol", sort=False):
        ts = g["timestamp"].to_numpy(dtype=np.int64)
        is_lab = g["is_labeled"].astype(bool).to_numpy()
        labels = g["label"].to_numpy()
        lab_avail = g["label_available_at"].to_numpy()
        cuts = np.flatnonzero(np.diff(ts) != minute_ms) + 1
        bounds = np.r_[0, cuts, len(ts)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < window_size + target_offset:
                continue
            for i in range(a + window_size, b):
                if not is_lab[i]:
                    continue
                y = labels[i]
                if y not in class_values:
                    continue
                rows.append({
                    "symbol": sym,
                    "end_idx": i - 1,
                    "target_idx": i,
                    "window_end_ts": int(ts[i - 1]),
                    "target_ts": int(ts[i]),
                    "label": int(y),
                    "label_available_at": int(lab_avail[i]),
                    "split": split_name,
                })
    return pd.DataFrame(rows, columns=[
        "symbol", "end_idx", "target_idx", "window_end_ts", "target_ts",
        "label", "label_available_at", "split",
    ])


def apply_purge_embargo(wdf, split, *, train_end_ts, val_start_ts, val_end_ts,
                        purge_ms, embargo_ms):
    """Границы ячеек 25/62: train — правая purge-граница; val — обе; test — только левая."""
    if split == "train":
        keep = wdf["target_ts"] < (train_end_ts - purge_ms)
    elif split == "val":
        keep = ((wdf["target_ts"] >= val_start_ts + embargo_ms) &
                (wdf["target_ts"] < val_end_ts - purge_ms))
    elif split == "test":
        keep = wdf["target_ts"] >= val_end_ts + embargo_ms
    else:
        raise ValueError(split)
    return wdf.loc[keep].reset_index(drop=True)


def build_xy(full, windows_p, features, columns):
    """Сборка X/y по окнам (ячейки 34/48): строки с NaN/Inf отбрасываются, окна синхронизируются."""
    compute = features["compute_features_symbol"]
    by_symbol = {sym: g for sym, g in windows_p.groupby("symbol", sort=False)}
    x_parts, y_parts, keep_parts = [], [], []
    for sym, g_sym in full.groupby("symbol", sort=False):
        w_sym = by_symbol.get(sym)
        if w_sym is None or len(w_sym) == 0:
            continue
        end_idx = w_sym["end_idx"].to_numpy(dtype=np.int64)
        valid = (end_idx >= 0) & (end_idx < len(g_sym))
        if not valid.any():
            continue
        f_sym = compute(g_sym)
        x_sym = f_sym.iloc[end_idx[valid]][columns].to_numpy(dtype=np.float32)
        y_sym = w_sym["label"].to_numpy(dtype=np.int8)[valid]
        ok = ~np.isnan(x_sym).any(axis=1) & ~np.isinf(x_sym).any(axis=1)
        x_sym, y_sym = x_sym[ok], y_sym[ok]
        x_parts.append(x_sym)
        y_parts.append(y_sym)
        keep_parts.append(w_sym.index.to_numpy()[valid][ok])
        del f_sym
    if not x_parts:
        raise ValueError("Не собрано ни одного пригодного окна")
    x = np.vstack(x_parts)
    y = np.concatenate(y_parts).astype(np.int8)
    keep = np.concatenate(keep_parts)
    return x, y, windows_p.iloc[keep].reset_index(drop=True)


def labels_summary(labels_dir):
    """Краткая опись входных данных: файлы, байты и отпечаток списка «имя:размер»."""
    entries, total_bytes = [], 0
    for split in ("train", "val", "test"):
        folder = Path(labels_dir, split)
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("symbol=*.csv.gz")):
            size = path.stat().st_size
            entries.append(f"{split}/{path.name}:{size}")
            total_bytes += size
    manifest = hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()
    return {"files": len(entries), "bytes": total_bytes, "manifest_sha256": manifest}


def prepare_output(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Каталог результата уже существует: {path}")
    return path


def _safe_ratio(numerator, denominator):
    return np.divide(numerator, denominator,
                     out=np.zeros_like(numerator, dtype=float),
                     where=denominator > 0)


def val_metrics(y_true, y_pred, class_values):
    """Матрица ошибок и метрики по классам без внешних зависимостей (3 класса)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = list(class_values)
    index = {c: i for i, c in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for true, pred in zip(y_true, y_pred):
        matrix[index[true], index[pred]] += 1
    true_counts = matrix.sum(axis=1)
    pred_counts = matrix.sum(axis=0)
    precision = _safe_ratio(np.diag(matrix), pred_counts)
    recall = _safe_ratio(np.diag(matrix), true_counts)
    f1 = _safe_ratio(2.0 * precision * recall, precision + recall)
    return {
        "macro_f1": float(f1.mean()) if len(f1) else 0.0,
        "accuracy": float(_safe_ratio(np.trace(matrix), matrix.sum())),
        "per_class": {
            CLASS_NAMES[c]: {
                "precision": precision[i], "recall": recall[i],
                "f1": f1[i], "support": int(true_counts[i]),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix_rows_true_cols_pred": matrix.tolist(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/lightgbm_config.json")
    parser.add_argument("--labels", help="Каталог подготовленных свечей с метками (по умолчанию из конфига)")
    parser.add_argument("--notebook", help="Путь к ноутбуку (по умолчанию из конфига)")
    parser.add_argument("--output", default="artifacts/gbm_train")
    parser.add_argument("--export", action="store_true",
                        help="Собрать комплект инференса после обучения")
    parser.add_argument("--export-dir", default="artifacts/gbm/inference_repro")
    args = parser.parse_args(argv)

    t0 = time.time()
    config_path = resolve_path(args.config)
    config = load_config(config_path)
    labels_dir = resolve_path(args.labels or config["labels_dir"])
    notebook = resolve_path(args.notebook or config["notebook"])
    output = prepare_output(resolve_path(args.output))
    export_dir = resolve_path(args.export_dir)
    if args.export:
        prepare_output(export_dir)

    final_columns = list(config["feature_selection"]["final_12"])
    class_values = tuple(config["class_values"])
    minute_ms = int(config["minute_ms"])
    window_size = int(config["window_size"])
    purge_ms = int(config["purge_bars"]) * minute_ms
    embargo_ms = int(config["embargo_bars"]) * minute_ms
    train_end_ts = pd.Timestamp(config["train_end_date"], tz="UTC").value // 10**6
    val_start_ts = train_end_ts
    val_end_ts = pd.Timestamp(config["val_end_date"], tz="UTC").value // 10**6

    features, feature_43 = extract_features(notebook, final_columns)
    cols_33, cols_30 = validate_selection(config["feature_selection"], feature_43)

    print(f"[1/5] Чтение размеченных данных: {relative(labels_dir)}")
    full = load_split(labels_dir, "train")
    val = load_split(labels_dir, "val")

    print("[2/5] Окна и purge/embargo")
    windows_train = apply_purge_embargo(
        build_windows(full, "train", window_size=window_size,
                      target_offset=int(config["target_offset"]),
                      minute_ms=minute_ms, class_values=class_values),
        "train", train_end_ts=train_end_ts, val_start_ts=val_start_ts,
        val_end_ts=val_end_ts, purge_ms=purge_ms, embargo_ms=embargo_ms)
    windows_val = apply_purge_embargo(
        build_windows(val, "val", window_size=window_size,
                      target_offset=int(config["target_offset"]),
                      minute_ms=minute_ms, class_values=class_values),
        "val", train_end_ts=train_end_ts, val_start_ts=val_start_ts,
        val_end_ts=val_end_ts, purge_ms=purge_ms, embargo_ms=embargo_ms)
    print(f"  train: {len(windows_train):,} окон, val: {len(windows_val):,} окон")

    print(f"[3/5] Признаки: {len(cols_30)} колонок (после отбора 43 → 33 → 30)")
    X_train_nc, y_train, _ = build_xy(full, windows_train, features, cols_30)
    X_val_nc, y_val, _ = build_xy(val, windows_val, features, cols_30)
    idx_final = [cols_30.index(f) for f in final_columns]
    X_train = np.ascontiguousarray(X_train_nc[:, idx_final], dtype=np.float32)
    X_val = np.ascontiguousarray(X_val_nc[:, idx_final], dtype=np.float32)
    print(f"  X_train: {X_train.shape}, X_val: {X_val.shape}")

    print("[4/5] Обучение LightGBM@12 (ранняя остановка по val)")
    params = dict(config["params"])
    params["random_state"] = int(config["random_state"])
    params["n_jobs"] = int(config["n_jobs"])
    clf = lgb.LGBMClassifier(**params)
    clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(int(config["early_stopping_rounds"]), verbose=False)],
    )
    y_pred = clf.predict(X_val).astype(np.int8)
    metrics = val_metrics(y_val, y_pred, class_values)
    metrics["best_iteration"] = int(clf.best_iteration_)
    metrics["train_windows"] = int(X_train.shape[0])
    metrics["val_windows"] = int(X_val.shape[0])
    metrics["train_classes"] = {
        CLASS_NAMES[c]: int((y_train == c).sum()) for c in class_values}
    metrics["val_classes"] = {
        CLASS_NAMES[c]: int((y_val == c).sum()) for c in class_values}
    print(f"  val macro F1 = {metrics['macro_f1']:.4f}, best_iteration = {metrics['best_iteration']}")

    print(f"[5/5] Сохранение: {relative(output)}")
    output.mkdir(parents=True)
    # Сохранение через временный файл — как в ноутбуке (кириллица в пути).
    tmp = os.path.join(tempfile.gettempdir(), "lgb_12_final.txt")
    clf.booster_.save_model(tmp)
    shutil.copyfile(tmp, output / "lgb_12_final.txt")

    environment = {name: importlib.metadata.version(name)
                   for name in ("numpy", "pandas", "lightgbm")}
    environment["python"] = __import__("sys").version.split()[0]
    run_config = {
        "model_name": "LightGBM",
        "model_version": "lgb-12-repro-" + sha(output / "lgb_12_final.txt")[:12],
        "window_size": window_size,
        "forecast_horizon": 1,
        "label_horizon": 10,
        "class_values": list(class_values),
        "use_rd": False,
        "label_alignment": "target_row",
        "feature_columns": final_columns,
        "params": params,
        "environment": environment,
        "source_notebook": relative(notebook),
        "source_config": relative(config_path),
    }
    (output / "config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "script": "src/models/trainLightGBM.py",
        "script_sha256": sha(Path(__file__)),
        "config_sha256": sha(config_path),
        "notebook_sha256": sha(notebook),
        "labels_dir": relative(labels_dir),
        "labels_input": labels_summary(labels_dir),
        "label_definition_sha256": (
            sha(labels_dir / "label-definition.json")
            if (labels_dir / "label-definition.json").is_file() else None),
        "rows": {"train": int(len(full)), "val": int(len(val))},
        "windows_after_purge_embargo": {
            "train": int(len(windows_train)), "val": int(len(windows_val))},
        "samples_after_nan_filter": {
            "train": int(X_train.shape[0]), "val": int(X_val.shape[0])},
        "feature_columns_final": final_columns,
        "environment": environment,
        "notebook_cell_mapping": {
            "load_split": "3–4", "build_windows": "23", "apply_purge_embargo": "25",
            "build_xy": "34/48", "train": "65", "feature_selection": "46/56/60 (списки из конфига)"},
        "catboost_reproduced": False,
        "hyperparameter_search_reproduced": False,
        "duration_seconds": round(time.time() - t0, 1),
    }
    (output / "generation-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.export:
        from src.models.export_lightgbm import export_bundle
        export_bundle(output / "lgb_12_final.txt", final_columns, notebook, export_dir)
        print(f"  комплект инференса: {relative(export_dir)}")

    print("Готово:", relative(output))
    return {"output": str(output), "macro_f1_val": metrics["macro_f1"]}


if __name__ == "__main__":
    main()
