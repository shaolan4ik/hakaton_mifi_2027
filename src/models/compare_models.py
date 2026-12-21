"""Compare frozen models on identical target_row windows; CPU only, no training/API."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from src.data.datasetCNN import DatasetCNN
from src.models.predictCNN import CNNPredictor
from src.models.predictLightGBM import LightGBMPredictor
from src.models.evaluateCNN import evaluate_sequences
from src.models.notebook_rule import features as notebook_rule_features, predict as notebook_rule_predict

ROOT = Path(__file__).resolve().parents[2]
CLASSES = np.array([-1, 0, 1])
NAMES = ["majority", "rule", "lightgbm", "cnn65"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def cnn_batch(normalizer, symbol, values, ends):
    """Vectorized equivalent of transform_window, including reset at each window start."""
    x = values[ends[:, None] + np.arange(-63, 1)].copy()
    if normalizer.mode == "relative_robust":
        previous = np.empty(x.shape[:2])
        previous[:, 0] = x[:, 0, 0]
        previous[:, 1:] = x[:, :-1, 3]
        if np.any(previous <= 0) or np.any(x[:, :, 4] < 0):
            raise ValueError("Invalid OHLCV for relative normalization")
        x[:, :, :4] = x[:, :, :4] / previous[:, :, None] - 1
        x[:, :, 4] = np.log1p(x[:, :, 4])
    p = normalizer.stats[symbol]
    return ((x - np.array(p["median"])) / np.array(p["scale"])).astype(np.float32).transpose(0, 2, 1).copy()




def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=ROOT / "data/processed/ready", type=Path, help="Expanded Variant E with train/val/test")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/comparison.json")
    parser.add_argument("--output", default=ROOT / "artifacts/comparison-test", type=Path, help="New output directory; never overwritten")
    parser.add_argument("--symbols", nargs="+", help="Explicit subset; marks report as limited")
    parser.add_argument("--max-windows-per-symbol", type=int, help="Prefix only for smoke check")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    for name in ["data_dir", "output", "config"]:
        setattr(args, name, (ROOT / getattr(args, name)).resolve())
    if args.output.exists(): parser.error("Output already exists; use a new directory")
    if args.batch_size < 1 or args.threads < 1 or (args.max_windows_per_symbol is not None and args.max_windows_per_symbol < 1):
        parser.error("Sizes and thread count must be positive")
    if args.symbols and len(set(args.symbols)) != len(args.symbols): parser.error("Duplicate symbols")
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    cnn_dir, lgb_dir = ROOT / config["cnn_directory"], ROOT / config["lightgbm_directory"]
    cnn, lgb = CNNPredictor(cnn_dir), LightGBMPredictor(lgb_dir)
    if cnn.normalizer.use_rd or cnn.config.get("label_alignment") != "target_row" or cnn.postprocessing["method"] != "none":
        raise ValueError("Expected raw CNN65 without RD and target_row alignment")
    if cnn.normalizer.mode != "relative_robust":
        raise ValueError("This comparison expects the shipped relative_robust CNN65")
    threshold_path = ROOT / config["rule_thresholds"]
    thresholds = json.loads(threshold_path.read_text(encoding="utf-8"))
    if thresholds["calibration_split"] != "train": raise ValueError("Rule thresholds must be frozen from train")
    train = json.loads((cnn_dir / "metrics.json").read_text(encoding="utf-8"))["train_dataset"]["class_counts"]
    majority = int(CLASSES[np.argmax([train[str(c)] for c in CLASSES])])
    model_files = [cnn_dir / n for n in ["config.json", "model.pt", "normalization.json", "postprocessing.json", "metrics.json"]]
    model_files += [lgb_dir / n for n in ["config.json", "lgb_12_final.txt", "FEATURE_COLS_FINAL.json", "features_final.py"]]
    model_files += [threshold_path, args.config, ROOT / "configs/split_config.json", Path(__file__), ROOT / "src/models/notebook_rule.py", ROOT / "notebooks/Classic_ML_descision_2.ipynb"]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in model_files}
    ds_config = dict(cnn.config)
    ds_config.pop("labels_dir", None)
    ds_config["data_dir"] = str(args.data_dir.resolve())
    print("Building shared windows...", flush=True)
    dataset = DatasetCNN(ds_config, args.split, cnn.normalizer, set(args.symbols) if args.symbols else None, ROOT)
    original_count = len(dataset)
    if args.max_windows_per_symbol:
        for b in dataset.blocks:
            b.ends, b.targets = b.ends[:args.max_windows_per_symbol], b.targets[:args.max_windows_per_symbol]
        dataset.offsets = [0]
        for b in dataset.blocks: dataset.offsets.append(dataset.offsets[-1] + len(b.ends))
        dataset.class_counts = np.bincount(np.concatenate([b.targets for b in dataset.blocks]), minlength=3)
    print(f"Shared windows: {len(dataset)}; symbols: {len(dataset.blocks)}; majority: {majority}", flush=True)
    spec = importlib.util.spec_from_file_location("comparison_bundle_features", lgb_dir / "features_final.py")
    feature_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(feature_module)
    probabilities = {name: np.empty((len(dataset), 3), dtype=np.float32) for name in NAMES}
    args.output.mkdir(parents=True)
    save(args.output / "run-start.json", {"status": "running", "argv": sys.argv, "config": config,
         "hashes": hashes, "dataDir": str(args.data_dir.resolve()), "split": args.split,
         "majorityFromTrain": majority, "ruleFrozenBeforeEvaluation": True})
    offset, audits, inputs, parity = 0, [], [], []
    with gzip.open(args.output / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as output:
        for index, block in enumerate(dataset.blocks, 1):
            symbol, ts, values, ends = block.symbol, block.timestamps, block.features, block.ends.astype(int)
            n = len(ends)
            frame = pd.DataFrame(values, columns=cnn.feature_columns)
            frame.insert(0, "timestamp", ts)
            matrix = np.full((len(ts), 12), np.nan, dtype=np.float32)
            cuts = np.r_[0, np.flatnonzero(np.diff(ts) != 60000) + 1, len(ts)]
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a >= 64:
                    f = feature_module.compute_features_symbol(frame.iloc[a:b].reset_index(drop=True))
                    matrix[a:b] = f[lgb.engineered_features].to_numpy(dtype=np.float32)
            x_lgb = matrix[ends]
            if not np.isfinite(x_lgb).all(): raise ValueError(f"Nonfinite shared LightGBM features: {symbol}")
            out_lgb = lgb.model.predict(x_lgb, num_threads=args.threads)
            probabilities["lightgbm"][offset:offset+n] = out_lgb
            for begin in range(0, n, args.batch_size):
                stop = min(n, begin + args.batch_size)
                x = cnn_batch(cnn.normalizer, symbol, values, ends[begin:stop])
                with torch.inference_mode():
                    p = torch.softmax(cnn.model(torch.from_numpy(x)), dim=1).numpy()
                probabilities["cnn65"][offset+begin:offset+stop] = p
            rule = notebook_rule_predict(notebook_rule_features(values[:,3])[ends], thresholds["thresholds"])
            probabilities["rule"][offset:offset+n] = np.eye(3)[rule+1]
            probabilities["majority"][offset:offset+n] = np.eye(3)[np.full(n, majority+1)]
            max_feature_diff = max_probability_diff = 0.0
            for j in sorted(set([0, n//2, n-1])):
                end = ends[j]
                window = frame.iloc[end-63:end+1].copy()
                window["symbol"] = symbol
                single = lgb.compute_features(window)
                np.testing.assert_allclose(single, x_lgb[j], rtol=config["feature_parity_rtol"], atol=config["feature_parity_atol"])
                max_feature_diff = max(max_feature_diff, float(np.max(np.abs(single-x_lgb[j]))))
                np.testing.assert_array_equal(cnn_batch(cnn.normalizer, symbol, values, np.array([end]))[0].T,
                    cnn.normalizer.transform_window(symbol, values[end-63:end+1], int(ts[end])))
                for predictor, name in [(lgb, "lightgbm"), (cnn, "cnn65")]:
                    single_p = predictor.predict_window(symbol, window, as_of_ms=int(ts[end])+60000)
                    vector = [single_p["probabilities"][str(c)] for c in CLASSES]
                    np.testing.assert_allclose(vector, probabilities[name][offset+j], rtol=1e-5, atol=2e-6)
                    if single_p["label"] != int(CLASSES[probabilities[name][offset+j].argmax()]):
                        raise ValueError("Batch and online class differ")
                    max_probability_diff = max(max_probability_diff, float(np.max(np.abs(np.array(vector)-probabilities[name][offset+j]))))
            parity.append({"symbol": symbol, "checkedWindows": len(set([0,n//2,n-1])),
                           "maxFeatureDifference": max_feature_diff, "maxProbabilityDifference": max_probability_diff})
            target_ts = ts[ends] + 60000
            rows = pd.DataFrame({"symbol": symbol, "window_start_timestamp": ts[ends-63],
                "window_end_timestamp": ts[ends], "target_timestamp": target_ts,
                "label_available_at": target_ts + 11*60000, "true_label": CLASSES[block.targets]})
            for name in NAMES:
                p = probabilities[name][offset:offset+n]
                if not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(axis=1),1,atol=1e-5):
                    raise ValueError("Invalid prediction probabilities")
                rows[name] = CLASSES[p.argmax(axis=1)]
                if name in ["cnn65", "lightgbm"]:
                    for k,c in enumerate(CLASSES): rows[f"{name}_p_{c}"] = p[:,k]
            rows.to_csv(output,index=False,header=offset==0)
            file = args.data_dir / args.split / f"symbol={symbol}.csv.gz"
            inputs.append({"path": f"{args.split}/{file.name}", "sha256": digest(file)})
            audits.append({"symbol": symbol, "candles": len(ts), "sharedWindows": n,
                           "ruleThresholds": thresholds["thresholds"]})
            offset += n
            print(f"[{index}/{len(dataset.blocks)}] {symbol}: {n} windows; elapsed {time.monotonic()-started:.0f}s", flush=True)
    reports, summary = {}, []
    for name in NAMES:
        metrics,daily,symbols,boundaries,confidence,temporal = evaluate_sequences(dataset,probabilities[name],ds_config,
            config["switch_tolerance_minutes"],.6)
        reports[name] = {"metrics": metrics, "time_metrics": temporal,
                         "confidence": confidence if name in ["cnn65","lightgbm"] else None}
        save(args.output/f"{name}.json",reports[name])
        pd.DataFrame(daily).to_csv(args.output/f"{name}-by-day.csv",index=False)
        pd.DataFrame(symbols).to_csv(args.output/f"{name}-by-symbol.csv",index=False)
        switch = temporal["tolerant_switches"]
        summary.append({"model":name,"windows":len(dataset),"macro_f1":metrics["macro_f1"],
            "accuracy":metrics["accuracy"],"balanced_accuracy":metrics["balanced_accuracy"],
            "false_switch_rate":switch["false_switch_rate"],"missed_switch_rate":switch["missed_switch_rate"]})
    for path,hash_value in hashes.items():
        if digest(ROOT/path)!=hash_value: raise RuntimeError("Model/config/code changed during run")
    pd.DataFrame(summary).to_csv(args.output/"summary.csv",index=False)
    scope = "limited" if args.symbols or args.max_windows_per_symbol else "full"
    report = {"status":"complete","scope":scope,"split":args.split,"windows":len(dataset),
        "symbols":len(dataset.blocks),"sharedWindowsBeforeSmokeLimit":original_count,
        "selection":"DatasetCNN target_row: 64 input candles plus 11 future candles for confirmed E label; stride 1; same keys for all models",
        "excludedUnknownSymbols":dataset.skipped_new_symbols,"symbolsWithoutWindows":dataset.symbols_without_windows,
        "candidatesBeforeLabelFilter":dataset.candidate_count,"classCounts":dataset.class_counts.tolist(),
        "config":config,"majorityLabel":majority,"trainClassCounts":train,"hashes":hashes,"inputs":inputs,
        "coverage":audits,"parity":parity,"summary":summary,"seconds":time.monotonic()-started,
        "versions":{p:importlib.metadata.version(p) for p in ["numpy","pandas","torch","lightgbm"]},
        "limitations":["October test was previously viewed; this is not a pristine independent holdout.",
            "Models have different historical selection pipelines; common evaluation keys do not imply identical training sets.",
            "Symbols without train CNN normalization are excluded; no test warmup fitting.",
            "Switch delays are conditional on matching same class transition within +/-3 minutes; not turn-detection or financial performance.",
            "Feature batch parity sampled at first/middle/last shared window per symbol; float tolerances recorded."]}
    save(args.output/"comparison.json",report)
    lines=[f"# Model comparison ({args.split}, {scope})", "",f"Shared windows: {len(dataset)}; symbols: {len(dataset.blocks)}.",
        "", "| Model | Macro F1 | Accuracy | Balanced accuracy |", "|---|---:|---:|---:|"]
    lines += [f"| {r['model']} | {r['macro_f1']:.6f} | {r['accuracy']:.6f} | {r['balanced_accuracy']:.6f} |" for r in summary]
    lines += ["", "Limitations:"]+[f"- {s}" for s in report["limitations"]]
    (args.output/"evaluation.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    print("Complete:",args.output,flush=True)


if __name__ == "__main__": main()
