"""Read data for two charts without changing the worker's database."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pandas as pd


def _frame(rows, column):
    frame = pd.DataFrame(rows, columns=["timestamp", column])
    frame["time"] = pd.to_datetime(frame.pop("timestamp"), unit="ms", utc=True)
    # A line stops at a missing minute; we do not fill unobserved points.
    frame["segment"] = frame["time"].diff().dt.total_seconds().fillna(60).ne(60).cumsum()
    return frame


def load_chart_data(path, symbol=None, *, bundle_id=None):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        db.execute("BEGIN")
        metadata = dict(db.execute("SELECT key,value FROM metadata"))
        health = json.loads(metadata.get("health", "{}"))
        symbols = [r[0] for r in db.execute(
            "SELECT DISTINCT symbol FROM candles WHERE timeframe='1m' ORDER BY symbol")]
        symbol = symbol if symbol is not None else (symbols[0] if symbols else None)
        if symbol is not None and symbol not in symbols:
            raise ValueError("Unknown instrument")
        rows = db.execute("""
            SELECT timestamp,features FROM candles WHERE symbol=? AND timeframe='1m'
            ORDER BY timestamp
        """, (symbol,)).fetchall()
        prices = [[timestamp + 60_000, json.loads(features)[4]] for timestamp, features in rows]
        models = health.get("models") or ([{"bundleId": health["bundleId"], "label": "CNN65 без RD"}]
                                           if health.get("bundleId") else [])
        bundle_id = bundle_id or health.get("bundleId")
        if bundle_id is not None and bundle_id not in [model["bundleId"] for model in models]:
            raise ValueError("Unknown model")
        predictions = []
        if rows and bundle_id:
            saved = db.execute("""
                SELECT payload FROM predictions WHERE symbol=? AND timeframe='1m'
                AND bundle_id=? AND window_end>=? AND window_end<=? ORDER BY window_end
            """, (symbol, bundle_id, rows[0][0], rows[-1][0])).fetchall()
            for (payload,) in saved:
                prediction = json.loads(payload)
                if prediction["status"] == "READY":
                    predictions.append([prediction["targetTimestamp"], prediction["direction"]])
        row = db.execute("SELECT payload FROM statuses WHERE bundle_id=? AND symbol=?",
                         (bundle_id, symbol)).fetchone()
        return {"symbols": symbols, "symbol": symbol, "mode": metadata.get("mode"),
                "models": models, "bundleId": bundle_id,
                "health": health, "status": json.loads(row[0]) if row else {},
                "prices": _frame(prices, "close"),
                "predictions": _frame(predictions, "direction")}
