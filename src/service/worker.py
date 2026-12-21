"""CPU inference worker: GET source -> validated candles -> models -> SQLite receiver."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from filelock import FileLock, Timeout

from src.models.predictCNN import PredictionUnavailable
from src.service.state import StateConflict, encode
from src.transport.marketscreener import (
    APIClient, COLUMNS, ContractError, MINUTE_MS, SourceError,
    decode_window, utc_ms, validate_envelope, validate_rd_provenance,
)


def bundle_fingerprint(directory, kind="cnn"):
    """Changing weights, features, scaler or postprocessing creates a new namespace."""
    directory = Path(directory)
    digest = hashlib.sha256()
    names = (("config.json", "lgb_12_final.txt", "FEATURE_COLS_FINAL.json", "features_final.py")
             if kind == "lightgbm" else
             ("config.json", "model.pt", "normalization.json", "postprocessing.json"))
    for name in names:
        digest.update(name.encode())
        path = directory / name
        if not path.exists():
            if name != "postprocessing.json":
                raise FileNotFoundError(path)
            digest.update(b"absent")
            continue
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _iso(timestamp):
    return datetime.fromtimestamp(timestamp / 1000, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class InferenceWorker:
    def __init__(self, predictor, store, *, bundle_id, allow_inferred_timestamps=False, mode="live", label=None):
        if predictor.window_size != 64 or predictor.horizon != 1:
            raise ValueError("Worker requires the 64-bar 1m direction model")
        self.predictor = predictor
        self.store = store
        self.bundle_id = bundle_id
        self.mode = mode
        self.normalizer = predictor.normalizer
        self.use_rd = self.normalizer.use_rd if self.normalizer is not None else False
        self.label = label or predictor.config["model_name"] + (" + RD" if self.use_rd else " no RD")
        self.allow_inferred_timestamps = allow_inferred_timestamps
        self.warmup = self.normalizer.new_symbol_warmup_minutes if self.normalizer is not None else 0
        calibrations = store.load_calibrations(bundle_id) if self.normalizer is not None else {}
        for symbol, stats in calibrations.items():
            if symbol in predictor.normalizer.stats:
                if predictor.normalizer.stats[symbol] != stats:
                    raise ValueError("Persisted calibration conflicts with model normalizer")
            else:
                median, scale = np.asarray(stats["median"]), np.asarray(stats["scale"])
                n = len(predictor.feature_columns)
                if (stats.get("source") != "warmup" or stats.get("n_rows") != self.warmup or
                        median.shape != (n,) or scale.shape != (n,) or
                        not np.isfinite(median).all() or not np.isfinite(scale).all() or
                        np.any(scale <= 0)):
                    raise ValueError("Invalid persisted calibration")
                predictor.normalizer.stats[symbol] = stats
        for symbol, saved in store.load_stream_states(bundle_id).items():
            predictor.stream.restore_state(symbol, saved)

    def _message(self, symbol, end, now, status, reason=None):
        identity = f"{self.mode}|{self.bundle_id}|{symbol}|1m|{end}"
        return {
            "schemaVersion": "direction-result-v1", "mode": self.mode,
            "processingId": hashlib.sha256(identity.encode()).hexdigest(),
            "bundleId": self.bundle_id,
            "modelName": self.predictor.config["model_name"],
            "modelVersion": self.predictor.config["model_version"],
            "modelLabel": self.label,
            "symbol": symbol, "timeframe": "1m", "windowEndTimestamp": end,
            "generatedAt": _iso(now), "status": status, "reason": reason,
        }

    def _process_window(self, window, now, rd_observations=None):
        symbol, end = window.symbol, window.end
        inputs = [
            [c["timestamp"], *[float(c[k]) for k in COLUMNS]] for c in window.candles
        ]
        if rd_observations is not None:
            inputs = {"features": inputs, "rdProvenance": rd_observations}
        fingerprint = hashlib.sha256(encode(inputs).encode()).hexdigest()
        previous = self.store.get_prediction(self.bundle_id, symbol, end)
        if previous:
            if previous[0] != fingerprint:
                raise StateConflict("Different input for an already predicted window")
            return self._message(symbol, end, now, "DUPLICATE", "Window was already predicted")
        latest = self.store.latest_prediction_end(self.bundle_id, symbol)
        if latest is not None and end < latest:
            raise StateConflict("Out-of-order window")
        # A model without calibration must not prune the other models' warmup history.
        self.store.ingest(symbol, window.candles, retain=max(1440, self.warmup))
        if rd_observations is not None:
            self.store.ingest_rd_provenance(symbol, rd_observations)

        normalizer = self.predictor.normalizer
        if normalizer is not None and symbol not in normalizer.stats:
            history = self.store.contiguous_history(symbol, end, self.warmup,
                                                    require_rd=normalizer.use_rd)
            progress = self._message(symbol, end, now, "WARMUP", "Collecting continuous calibration history")
            progress.update(pointsCollected=len(history), expectedPoints=self.warmup)
            if len(history) == self.warmup:
                values = np.array([[c[k] for k in self.predictor.feature_columns] for c in history])
                timestamps = np.array([c["timestamp"] for c in history], dtype=np.int64)
                normalizer.fit_new_symbol(symbol, values, timestamps)
                self.store.save_calibration(self.bundle_id, symbol, normalizer.stats[symbol])
                progress["reason"] = "Calibration complete; waiting for the next closed bar"
            return progress
        stats = normalizer.stats[symbol] if normalizer is not None else {"source": "window_features"}
        if stats["source"] == "warmup" and end <= stats["last_timestamp"]:
            progress = self._message(symbol, end, now, "WARMUP", "Window must end after calibration")
            progress.update(pointsCollected=stats["n_rows"], expectedPoints=self.warmup)
            return progress

        prediction = self.predictor.predict_window(symbol, window.candles, as_of_ms=now)
        result = self._message(symbol, end, now, "READY")
        result.update({
            "direction": prediction["label"],
            "directionName": {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}[prediction["label"]],
            "confidence": prediction["confidence"], "probabilities": prediction["probabilities"],
            "windowStartTimestamp": window.candles[0]["timestamp"],
            "targetTimestamp": prediction["target_timestamp"],
            "windowCloseTimestamp": end + MINUTE_MS,
            "normalizationSource": stats["source"], "timestampSource": window.timestamp_source,
            "postprocessing": dict(self.predictor.postprocessing),
            "labelAlignment": self.predictor.config.get("label_alignment", "interval_end"),
        })
        if rd_observations is not None:
            result["rdVersion"] = rd_observations[-1]["rdVersion"]
        self.store.save_prediction(self.bundle_id, symbol, end, fingerprint, result)
        self.store.save_stream_state(self.bundle_id, symbol, self.predictor.stream.export_state(symbol))
        return result

    def process(self, payload, *, now_ms):
        if type(now_ms) is not int or now_ms < 0:
            raise ValueError("now_ms must be nonnegative integer UTC milliseconds")
        items = validate_envelope(payload)
        if utc_ms(payload["generatedAt"]) > now_ms + 30_000:
            raise ContractError("Response generation time is in the future")
        symbols = [i.get("symbol") for i in items if isinstance(i, dict) and isinstance(i.get("symbol"), str)]
        if len(symbols) != len(set(symbols)):
            raise ContractError("Duplicate symbols in the same envelope")
        results = []
        for item in items:
            symbol = item.get("symbol", "UNKNOWN") if isinstance(item, dict) else "UNKNOWN"
            if not isinstance(symbol, str):
                symbol = "UNKNOWN"
            end = item.get("windowEndTimestamp") if isinstance(item, dict) else None
            if type(end) is not int:
                end = None
            had_scaler = self.normalizer is not None and symbol in self.normalizer.stats
            previous_stream = self.predictor.stream.export_state(symbol)
            try:
                if isinstance(item, dict) and item.get("state") != "READY":
                    state = "WARMUP" if item.get("state") == "WARMUP" else "ERROR"
                    result = self._message(symbol, end, now_ms, state, "Source window is not READY")
                else:
                    window = decode_window(item, allow_inferred_timestamps=self.allow_inferred_timestamps)
                    # Reject stale/open windows before adding them to calibration history.
                    age = now_ms - window.end
                    if age < MINUTE_MS:
                        raise PredictionUnavailable("WARMUP", "Last candle is not closed")
                    if age > 15 * MINUTE_MS:
                        raise PredictionUnavailable("STALE", "Last candle is older than 15 minutes")
                    observations = (validate_rd_provenance(item, window, now_ms)
                                    if self.use_rd else None)
                    with self.store.transaction():
                        result = self._process_window(window, now_ms, observations)
                        result["sourceGeneratedAt"] = payload["generatedAt"]
                        self.store.save_status(self.bundle_id, symbol, result)
                    results.append(result)
                    continue
            except PredictionUnavailable as exc:
                result = self._message(symbol, end, now_ms, exc.status, exc.reason)
            except (ContractError, StateConflict) as exc:
                result = self._message(symbol, end, now_ms, "ERROR", str(exc))
            except Exception:
                # No raw exception text: transport/configuration exceptions may contain secrets.
                result = self._message(symbol, end, now_ms, "ERROR", "Inference or state persistence failed")
            self.predictor.stream.restore_state(symbol, previous_stream)
            if self.normalizer is not None and not had_scaler:
                self.predictor.normalizer.stats.pop(symbol, None)
            result["sourceGeneratedAt"] = payload["generatedAt"]
            with self.store.transaction():
                self.store.save_status(self.bundle_id, symbol, result)
            results.append(result)
        return results


class MultiModelWorker:
    def __init__(self, workers, registry):
        self.workers = workers
        self.registry = registry

    def process(self, payload, *, now_ms):
        results = []
        for worker in self.workers:
            results.extend(worker.process(payload, now_ms=now_ms))
        return results


def load_model_workers(config, store, *, mode):
    from src.models.predictCNN import CNNPredictor
    entries = config.get("models") or [{"directory": config["model_dir"], "label": "CNN65 без RD"}]
    workers, registry = [], []
    # Validate every selected bundle before loading any; never fall back to deployment.
    for entry in entries:
        kind = entry.get("type", "cnn")
        if kind not in ("cnn", "lightgbm"):
            raise ValueError("Unknown model type")
        required = (["config.json", "lgb_12_final.txt", "FEATURE_COLS_FINAL.json", "features_final.py"]
                    if kind == "lightgbm" else ["config.json", "model.pt", "normalization.json"])
        missing = [name for name in required if not (ROOT / entry["directory"] / name).is_file()]
        if missing:
            raise ValueError(f"Model bundle is incomplete: {entry['directory']} (missing: {', '.join(missing)}). "
                             "Provide the complete model bundle. See README.md.")
    for entry in entries:
        directory = ROOT / entry["directory"]
        kind = entry.get("type", "cnn")
        if kind == "lightgbm":
            from src.models.predictLightGBM import LightGBMPredictor
            predictor = LightGBMPredictor(directory)
        elif kind == "cnn":
            predictor = CNNPredictor(directory)
        else:
            raise ValueError("Unknown model type")
        bundle_id = bundle_fingerprint(directory, kind)
        if any(model["bundleId"] == bundle_id for model in registry):
            raise ValueError("The same model bundle was configured more than once")
        worker = InferenceWorker(predictor, store, bundle_id=bundle_id, mode=mode,
                                 label=entry["label"],
                                 allow_inferred_timestamps=config["allow_inferred_timestamps"])
        workers.append(worker)
        registry.append({"bundleId": bundle_id, "label": entry["label"],
                         "modelName": predictor.config["model_name"], "useRD": worker.use_rd,
                         "featureColumns": list(getattr(predictor, "engineered_features", predictor.feature_columns)),
                         "labelAlignment": predictor.config.get("label_alignment", "interval_end"),
                         "postprocessing": dict(predictor.postprocessing)})
    return MultiModelWorker(workers, registry)


ROOT = Path(__file__).resolve().parents[2]


def _log(event, **fields):
    print(encode({"time": _iso(time.time_ns() // 1_000_000), "event": event, **fields}),
          file=sys.stderr, flush=True)


def _snapshot(store, path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schemaVersion": "worker-snapshot-v1", "summary": store.summary(),
               "results": results, "predictions": store.latest_predictions(100)}
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _run(args, config):
    import torch
    from src.models.predictCNN import CNNPredictor
    from src.service.state import StateStore

    mode = "replay" if args.replay else "live"
    db_path = ROOT / (args.db or config["replay_database" if args.replay else "database"])
    output = ROOT / (args.output or config["replay_output" if args.replay else "output"])
    if args.status:
        if not db_path.is_file():
            raise ValueError("State database does not exist; start the worker first")
        with StateStore(db_path, mode=mode) as store:
            summary = store.summary()
            health = summary["health"] or {}
            age = time.time_ns() // 1_000_000 - health.get("heartbeatMs", 0)
            summary["ready"] = bool(health.get("running") and health.get("modelReady") and
                                    health.get("sourceReachable") and 0 <= age <= config["poll_seconds"] * 3000)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(db_path) + ".worker.lock", timeout=0):
            return _execute(args, config, mode, db_path, output)
    except Timeout:
        raise ValueError("Another worker is already running for this state database") from None


def _execute(args, config, mode, db_path, output):
    import torch
    from src.models.predictCNN import CNNPredictor
    from src.service.state import StateStore

    username, password = os.environ.get("MS_API_USERNAME"), os.environ.get("MS_API_PASSWORD")
    if args.prompt_credentials and not args.replay:
        username = username or input("API login: ").strip()
        password = password or getpass.getpass("API password (input is hidden): ")
    if not args.replay and (not username or not password):
        raise ValueError("Set MS_API_USERNAME and MS_API_PASSWORD, or use deployment/Run-MarketScreener.cmd")
    torch.set_num_threads(config["cpu_threads"])
    all_ok, results = True, []
    with StateStore(db_path, mode=mode) as store:
        worker = load_model_workers(config, store, mode=mode)
        bundle_id = worker.registry[0]["bundleId"]
        health = {"running": True, "modelReady": True, "sourceReachable": False,
                  "mode": mode, "bundleId": bundle_id, "heartbeatMs": time.time_ns() // 1_000_000}
        health["models"] = worker.registry
        store.set_health(health)
        _log("started", mode=mode, device="cpu", bundleId=bundle_id)

        def consume(payload, now):
            nonlocal results, all_ok
            results = worker.process(payload, now_ms=now)
            all_ok = all_ok and all(r["status"] != "ERROR" for r in results)
            health.update(sourceReachable=True, heartbeatMs=time.time_ns() // 1_000_000,
                          lastResponseGeneratedAt=payload["generatedAt"],
                          itemCount=len(payload["items"]), resultCount=len(results),
                          statusCounts=dict(Counter(r["status"] for r in results)))
            health.pop("lastError", None)
            store.set_health(health)
            _snapshot(store, output, results)
            for result in results:
                print(encode(result), flush=True)
            _log("processed", items=len(payload["items"]), models=len(worker.registry),
                 results=len(results), statuses=health["statusCounts"])

        try:
            if args.replay:
                for filename in args.fixture:
                    payload = json.loads((ROOT / filename).read_text(encoding="utf-8-sig"))
                    consume(payload, utc_ms(payload.get("generatedAt")))
            else:
                with APIClient(config["api_url"], username, password) as client:
                    while True:
                        try:
                            payload = client.fetch()
                            consume(payload, time.time_ns() // 1_000_000)
                        except (SourceError, ContractError) as exc:
                            results = []
                            health.update(sourceReachable=False, heartbeatMs=time.time_ns() // 1_000_000,
                                          lastError=str(exc))
                            store.set_health(health)
                            _snapshot(store, output, results)
                            _log("source_error", reason=str(exc))
                            if args.once or not getattr(exc, "retryable", False):
                                return 2
                        if args.once:
                            break
                        time.sleep(config["poll_seconds"])
        finally:
            health.update(running=False, heartbeatMs=time.time_ns() // 1_000_000)
            store.set_health(health)
            _snapshot(store, output, results)
            _log("stopped", mode=mode)
    return 0 if all_ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/marketscreener-trained.json")
    parser.add_argument("--fixture", action="append", default=[], help="Saved API JSON; repeat for chronological replay")
    parser.add_argument("--replay", action="store_true", help="Use fixture generatedAt as simulated time and a separate database")
    parser.add_argument("--once", action="store_true", help="One live GET, then exit")
    parser.add_argument("--prompt-credentials", action="store_true", help="Ask for missing API credentials locally")
    parser.add_argument("--status", action="store_true", help="Print persisted health, readiness and per-symbol statuses")
    parser.add_argument("--db", help="Override the SQLite path")
    parser.add_argument("--output", help="Override the snapshot JSON path")
    parser.add_argument("--poll-seconds", type=float)
    parser.add_argument("--require-explicit-timestamps", action="store_true")
    args = parser.parse_args(argv)
    if args.fixture and not args.replay:
        parser.error("--fixture requires --replay; historical data must not be treated as live")
    if args.replay and not args.fixture and not args.status:
        parser.error("--replay requires at least one --fixture")
    if args.once and args.replay:
        parser.error("--once applies to live polling; replay already processes each fixture once")
    try:
        config = json.loads((ROOT / args.config).read_text(encoding="utf-8-sig"))
        if args.poll_seconds is not None:
            config["poll_seconds"] = args.poll_seconds
        if args.require_explicit_timestamps:
            config["allow_inferred_timestamps"] = False
        if (type(config["poll_seconds"]) not in (int, float) or
                not math.isfinite(config["poll_seconds"]) or not 1 <= config["poll_seconds"] <= 3600 or
                type(config["cpu_threads"]) is not int or not 1 <= config["cpu_threads"] <= 64 or
                type(config["allow_inferred_timestamps"]) is not bool):
            raise ValueError("Invalid poll interval, CPU threads or timestamp policy")
        return _run(args, config)
    except KeyboardInterrupt:
        return 130
    except (ValueError, FileNotFoundError, SourceError) as exc:
        _log("fatal", reason=str(exc))
        return 2
    except Exception as exc:
        _log("fatal", reason="Worker failed", errorType=type(exc).__name__)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
