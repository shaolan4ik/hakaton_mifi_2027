"""Independently read saved predictions and verify a completed comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.compare_models import ROOT, NAMES, digest, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=ROOT / "artifacts/comparison-test", type=Path)
    parser.add_argument("--data-dir", type=Path, help="Also verify the evaluated source CSV hashes")
    args = parser.parse_args()
    args.run_dir = (ROOT / args.run_dir).resolve()
    if args.data_dir is not None:args.data_dir = (ROOT / args.data_dir).resolve()
    directory = args.run_dir
    report = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    if report["status"] != "complete": raise ValueError("Run is not complete")
    for name, expected in report["hashes"].items():
        if digest(ROOT / name) != expected: raise ValueError(f"Changed model/code/config: {name}")
    if args.data_dir:
        for item in report["inputs"]:
            if digest(args.data_dir / item["path"]) != item["sha256"]:
                raise ValueError(f"Changed source data: {item['path']}")
        threshold_file = ROOT / report["config"]["rule_thresholds"]
        calibration = json.loads(threshold_file.read_text(encoding="utf-8"))
        for item in calibration["inputs"]:
            if digest(args.data_dir / item["path"]) != item["sha256"]:
                raise ValueError(f"Changed baseline train data: {item['path']}")
    matrices = {name: np.zeros((3,3),dtype=np.int64) for name in NAMES}
    count, last = 0, None
    for frame in pd.read_csv(directory/"predictions.csv.gz", chunksize=100000,
                            usecols=["symbol","window_end_timestamp","true_label",*NAMES],dtype={"symbol":str}):
        keys = pd.MultiIndex.from_frame(frame[["symbol","window_end_timestamp"]])
        if not keys.is_monotonic_increasing or not keys.is_unique or (last is not None and tuple(keys[0]) <= last):
            raise ValueError("Duplicate or unordered prediction keys")
        last = tuple(keys[-1])
        for name in ["true_label",*NAMES]:
            if not np.isin(frame[name].to_numpy(),[-1,0,1]).all(): raise ValueError("Invalid or missing class")
        y = frame.true_label.to_numpy(dtype=int)
        for name in NAMES:
            p = frame[name].to_numpy(dtype=int)
            matrices[name] += np.bincount((y+1)*3+(p+1),minlength=9).reshape(3,3)
        count += len(frame)
    if count != report["windows"]: raise ValueError("Prediction row count mismatch")
    for name in NAMES:
        expected = json.loads((directory/(name+".json")).read_text(encoding="utf-8"))["metrics"]["confusion_matrix"]
        if not np.array_equal(matrices[name],expected): raise ValueError(f"Confusion matrix differs from export: {name}")
    result = {"rows":count,"uniqueOrderedKeys":True,"allFourConfusionMatricesMatchExport":True,
              "modelCodeConfigHashesMatch":True,"sourceHashesChecked":bool(args.data_dir),
              "predictionsSha256":digest(directory/"predictions.csv.gz")}
    save(directory/"export-check.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == "__main__": main()
