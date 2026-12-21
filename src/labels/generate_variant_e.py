"""Reproduce Variant E using frozen parameters and the original notebook formulas.

The six calculation functions below are copied verbatim from
notebooks/label_variants_comparison.ipynb. No hyperparameter search or synthetic fallback.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MINUTE_MS = 60_000
COLS = ["timestamp", "symbol", "open", "high", "low", "close", "volume"]

def _merge_parts(parts):
    """Объединяет файлы одного инструмента: сортировка, типы, дубликаты, кратность минуте."""
    df = pd.concat(parts, ignore_index=True)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    stats = {"rows_raw": len(df)}

    bad_ts = df["timestamp"].isna()
    df = df.loc[~bad_ts]
    offgrid = (df["timestamp"] % MINUTE_MS != 0)
    stats["offgrid_dropped"] = int(offgrid.sum())
    df = df.loc[~offgrid]

    bad_price = ~np.isfinite(df["close"]) | (df["close"] <= 0)
    stats["bad_price_dropped"] = int(bad_price.sum())
    df = df.loc[~bad_price]

    df = df.sort_values("timestamp", kind="stable")
    dup = df["timestamp"].duplicated()
    stats["duplicates_dropped"] = int(dup.sum())
    df = df.loc[~dup].reset_index(drop=True)

    keep = ["timestamp"] + [c for c in COLS[2:] if c in df.columns]
    return df.loc[:, keep], stats


def build_grid(sym, df):
    """Раскладывает историю инструмента на минутную сетку без заполнения цен."""
    ts = df["timestamp"].to_numpy(dtype=np.int64)
    t0, t1 = int(ts[0]), int(ts[-1])
    n = (t1 - t0) // MINUTE_MS + 1
    idx = (ts - t0) // MINUTE_MS
    present = np.zeros(n, dtype=bool)
    present[idx] = True
    seg = np.full(n, -1, dtype=np.int64)
    starts = np.flatnonzero(present & np.r_[True, ~present[:-1]])
    ends = np.flatnonzero(present & np.r_[~present[1:], True]) + 1
    for k, (s, e) in enumerate(zip(starts, ends)):
        seg[s:e] = k

    def scat(v):
        out = np.full(n, np.nan)
        out[idx] = v
        return out

    return {"symbol": sym, "ts": t0 + np.arange(n, dtype=np.int64) * MINUTE_MS,
            "close": scat(df["close"].to_numpy(float)),
            "high": scat(df["high"].to_numpy(float)),
            "low": scat(df["low"].to_numpy(float)),
            "volume": scat(df["volume"].to_numpy(float)),
            "present": present, "segment_id": seg, "n_missing": int((~present).sum())}


def window_valid(present, horizon):
    """valid[t] = все минуты [t, t+horizon] существуют."""
    n = present.size
    valid = np.zeros(n, dtype=bool)
    if n <= horizon:
        return valid
    missing = np.concatenate(([0], np.cumsum((~present).astype(np.int64))))
    counts = missing[horizon + 1:] - missing[: n - horizon]
    valid[: n - horizon] = counts == 0
    return valid


def forward_block(close, present, horizon):
    """Возврат за окно, доля согласованных шагов, максимальный неблагоприятный ход."""
    n = close.size
    out = {k: np.full(n, np.nan) for k in ("r_fwd_pct", "path_agree", "mae_pct", "r_half_pct")}
    if n <= horizon:
        return out
    valid = window_valid(present, horizon)
    if not valid.any():
        return out
    win = np.lib.stride_tricks.sliding_window_view(close, horizon + 1)
    rel = (win / win[:, :1] - 1.0) * 100.0
    r = rel[:, -1]
    sgn = np.sign(r)
    steps = rel[:, 1:]
    agree = ((np.sign(steps) == sgn[:, None]) | (steps == 0.0)).mean(axis=1)
    adverse = np.maximum(0.0, -(sgn[:, None] * steps)).max(axis=1)
    m = valid[: n - horizon]
    out["r_fwd_pct"][: n - horizon][m] = r[m]
    out["path_agree"][: n - horizon][m] = agree[m]
    out["mae_pct"][: n - horizon][m] = adverse[m]
    out["r_half_pct"][: n - horizon][m] = rel[:, max(1, horizon // 2)][m]
    return out


def hysteresis_labels(r, enter_pct, exit_pct):
    """Состояние с гистерезисом: вход по enter, выход по exit, смена знака по enter."""
    out = np.full(r.size, np.nan)
    state = 0.0
    for i in range(r.size):
        v = r[i]
        if not np.isfinite(v):
            state = 0.0
            continue
        if state == 0.0:
            if v > enter_pct:
                state = 1.0
            elif v < -enter_pct:
                state = -1.0
        elif state > 0:
            if v < -enter_pct:
                state = -1.0
            elif abs(v) <= exit_pct:
                state = 0.0
        else:
            if v > enter_pct:
                state = 1.0
            elif abs(v) <= exit_pct:
                state = 0.0
        out[i] = state
    return out


def fit_delta(grid, fb, train_end_ms, q, floor, cap):
    # Порог как квантиль |r_H| ТОЛЬКО на строках train. Возвращает (порог, строк train).
    r = np.abs(fb["r_fwd_pct"])
    mask = np.isfinite(r) & (grid["ts"] < train_end_ms)
    n_train = int(mask.sum())
    if n_train < 100:
        return None, n_train
    return float(np.clip(np.quantile(r[mask], q), floor, cap)), n_train


def utc_ms(value):
    return int(pd.Timestamp(value, tz="UTC").value // 1_000_000)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def discover(directory):
    """Group raw day files or train/val/test CSVs by instrument filename."""
    grouped = defaultdict(list)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or not path.name.lower().endswith((".csv", ".csv.gz")):
            continue
        header = pd.read_csv(path, nrows=0).columns
        if not required.issubset(header):
            continue
        name = path.name.removesuffix(".gz").removesuffix(".csv").removeprefix("symbol=")
        grouped[name].append(path)
    if not grouped:
        raise ValueError("No real candle CSVs found; synthetic data are not generated")
    return grouped


def make_labels(symbol, frame, config):
    grid = build_grid(symbol, frame)
    h = config["horizon"]
    threshold = config["threshold"]
    block = forward_block(grid["close"], grid["present"], h)
    delta, train_rows = fit_delta(grid, block, utc_ms(threshold["train_end"]),
                                  threshold["quantile"], threshold["floor_pct"], threshold["cap_pct"])
    fallback = delta is None
    if fallback:
        delta = 0.20  # Exact fallback used by PRIMARY in the original notebook.
    returns = block["r_fwd_pct"]
    label = hysteresis_labels(returns, delta, delta * threshold["exit_ratio"])
    available = np.where(np.isnan(returns), -1, grid["ts"] + (h + 1) * MINUTE_MS)
    result = pd.DataFrame({
        "symbol": symbol, "timestamp": grid["ts"], "close": grid["close"],
        "label": label, "variant": "E", "deadband_pct": delta,
        "r_fwd_pct": returns, "path_agree": block["path_agree"], "mae_pct": block["mae_pct"],
        "label_available_at": available, "available_after_bars": np.where(np.isnan(returns), -1, h + 1),
        "is_labeled": np.isfinite(label),
    })
    return result.loc[grid["present"]].reset_index(drop=True), float(delta), train_rows, fallback


def compare(rows, reference):
    """Compare class, eligibility and all defined label metadata on identical keys."""
    ref = pd.read_csv(reference, usecols=lambda c: c in rows.columns,
                      dtype={"symbol": str}).set_index("timestamp", verify_integrity=True)
    got = rows.set_index("timestamp", verify_integrity=True)
    common = ref.index.intersection(got.index)
    a, b = ref.loc[common], got.loc[common]
    mismatch = {}
    bad = pd.Series(False, index=common)
    ref_labeled = a["is_labeled"].astype(str).str.lower().isin(["true", "1"])
    eligibility = ref_labeled.to_numpy() != b["is_labeled"].to_numpy()
    mismatch["is_labeled"] = int(eligibility.sum())
    bad |= eligibility
    for col in ["label", "deadband_pct", "r_fwd_pct", "path_agree", "mae_pct",
                "label_available_at", "available_after_bars"]:
        # Expanded data deliberately contain blank metadata on unlabeled rows.
        x = pd.to_numeric(a[col], errors="raise").to_numpy(dtype=float)
        y = pd.to_numeric(b[col], errors="raise").to_numpy(dtype=float)
        exact = col in ["label", "label_available_at", "available_after_bars"]
        equal = ((x == y) | (np.isnan(x) & np.isnan(y))) if exact else np.isclose(
            x, y, rtol=1e-10, atol=1e-12, equal_nan=True)
        different = ref_labeled.to_numpy() & ~equal
        mismatch[col] = int(different.sum())
        bad |= different
    return {"referenceRows": len(ref), "generatedRows": len(got), "commonRows": len(common),
            "missingKeys": len(ref.index.difference(got.index)),
            "extraKeys": len(got.index.difference(ref.index)),
            "mismatches": mismatch, "differentRows": int(bad.sum()),
            "exampleTimestamps": [int(x) for x in common[bad][:5]]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Real candle directory (recursive CSV/CSV.GZ)")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/generated-labels")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/variant_e.json")
    parser.add_argument("--compare-reference", type=Path, help="Existing expanded Variant E train/val/test directory")
    parser.add_argument("--symbols", nargs="+", help="Optional explicit subset for a short verification")
    args = parser.parse_args(argv)
    source, output = (ROOT / args.input).resolve(), (ROOT / args.output).resolve()
    if not source.is_dir():
        parser.error("Input directory does not exist")
    if output.exists() or source == output or source in output.parents or output in source.parents:
        parser.error("Output must be a new directory outside the input directory")
    if args.compare_reference:
        reference = (ROOT / args.compare_reference).resolve()
        if not reference.is_dir() or reference == output or reference in output.parents or output in reference.parents:
            parser.error("Reference directory must exist and be separate from output")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["variant"] != "E" or config["threshold"]["mode"] != "symbol_quantile":
        parser.error("Only the original Variant E symbol_quantile contract is supported")
    grouped = discover(source)
    symbols = sorted(args.symbols or grouped)
    if any(s not in grouped for s in symbols) or len(symbols) != len(set(symbols)):
        parser.error("Unknown or duplicate symbol")
    output.mkdir(parents=True)
    for split in config["splits"]:
        (output / split).mkdir()
    thresholds, audit, outputs, comparisons = {}, [], [], []
    reference_thresholds = None
    if args.compare_reference:
        reference_thresholds = pd.read_csv(reference / "deadband-by-symbol.csv", index_col=0)["deadband_pct"]
    for index, symbol in enumerate(symbols, 1):
        parts, inputs = [], []
        for path in grouped[symbol]:
            part = pd.read_csv(path, usecols=lambda c: c in COLS, dtype={"symbol": str})
            if "symbol" in part and not part["symbol"].eq(symbol).all():
                raise ValueError(f"Symbol column disagrees with filename: {path}")
            parts.append(part)
            inputs.append({"path": str(path.relative_to(source)), "sha256": sha256(path)})
        frame, stats = _merge_parts(parts)
        if frame.empty:
            raise ValueError(f"No valid real candles for {symbol}")
        rows, delta, count, fallback = make_labels(symbol, frame, config)
        thresholds[symbol] = delta
        threshold_equal = None
        if reference_thresholds is not None:
            threshold_equal = symbol in reference_thresholds.index and bool(np.isclose(
                delta, reference_thresholds.get(symbol, np.nan), rtol=1e-10, atol=1e-12))
        for split, bounds in config["splits"].items():
            selected = rows.loc[rows.timestamp.ge(utc_ms(bounds["start"])) & rows.timestamp.lt(utc_ms(bounds["end"]))]
            if selected.empty:
                continue
            path = output / split / f"symbol={symbol}.csv.gz"
            selected.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
            outputs.append({"path": path.relative_to(output).as_posix(), "rows": len(selected),
                            "labeled": int(selected.is_labeled.sum()), "sha256": sha256(path)})
            if args.compare_reference:
                ref = reference / split / path.name
                comparisons.append({"symbol": symbol, "split": split,
                                    **(compare(selected, ref) if ref.is_file() else {"missingReference": True})})
        audit.append({"symbol": symbol, **stats, "inputFiles": inputs, "trainThresholdRows": count,
                      "thresholdFallback": fallback, "thresholdMatchesReference": threshold_equal})
        print(f"[{index}/{len(symbols)}] {symbol}: {len(rows)} candles, threshold={delta:.12g}", flush=True)
    pd.Series(thresholds, name="deadband_pct").sort_index().to_csv(output / "deadband-by-symbol.csv")
    save_json(output / "label-definition.json", config)
    report = {"config": config, "input": str(source), "symbols": len(symbols),
              "rawInputRows": sum(a["rows_raw"] for a in audit), "outputRows": sum(o["rows"] for o in outputs),
              "audit": audit, "files": outputs, "comparison": comparisons,
              "sourceNotebookSha256": sha256(ROOT / "notebooks/label_variants_comparison.ipynb"),
              "generatorSha256": sha256(Path(__file__)),
              "note": "Notebook cleaning and threshold formulas preserved. No new purge/embargo row removal; applied downstream by training window selection."}
    if args.compare_reference:
        report["matchesReference"] = (all(a["thresholdMatchesReference"] for a in audit) and bool(comparisons)
            and all(not c.get("missingReference") and not c["missingKeys"] and not c["extraKeys"]
                    and not c["differentRows"] for c in comparisons))
    save_json(output / "generation-report.json", report)
    print(json.dumps({k: report[k] for k in ["symbols", "outputRows", "matchesReference"] if k in report}), flush=True)
    return 0 if report.get("matchesReference", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
