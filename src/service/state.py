"""Single SQLite receiver for candles, calibrations, predictions and diagnostics."""
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3


COLUMNS = ("rd_value", "open", "high", "low", "close", "volume")


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class StateConflict(ValueError):
    pass


class StateStore:
    def __init__(self, path, *, mode="live"):
        if mode not in ("live", "replay"):
            raise ValueError("Unknown state mode")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS candles (
                symbol TEXT NOT NULL, timeframe TEXT NOT NULL, timestamp INTEGER NOT NULL,
                features TEXT NOT NULL, PRIMARY KEY(symbol,timeframe,timestamp));
            CREATE TABLE IF NOT EXISTS calibrations (
                bundle_id TEXT NOT NULL, symbol TEXT NOT NULL, stats TEXT NOT NULL,
                PRIMARY KEY(bundle_id,symbol));
            CREATE TABLE IF NOT EXISTS predictions (
                bundle_id TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
                window_end INTEGER NOT NULL, input_hash TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(bundle_id,symbol,timeframe,window_end));
            CREATE TABLE IF NOT EXISTS statuses (
                bundle_id TEXT NOT NULL, symbol TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(bundle_id,symbol));
            CREATE TABLE IF NOT EXISTS stream_states (
                bundle_id TEXT NOT NULL, symbol TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(bundle_id,symbol));
            CREATE TABLE IF NOT EXISTS rd_observations (
                symbol TEXT NOT NULL, timestamp INTEGER NOT NULL, provenance TEXT NOT NULL,
                PRIMARY KEY(symbol,timestamp));
        """)
        try:
            with self.transaction():
                for key, value in (("schema_version", "1"), ("mode", mode)):
                    existing = self.db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
                    if existing and existing[0] != value:
                        raise ValueError(f"Database {key} mismatch; use a separate state database")
                    self.db.execute("INSERT OR IGNORE INTO metadata VALUES (?,?)", (key, value))
        except Exception:
            self.close()
            raise

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def ingest(self, symbol, candles, *, retain):
        """Called in a transaction; changing a closed observed bar aborts the batch."""
        for candle in candles:
            features = encode([float(candle[name]) for name in COLUMNS])
            timestamp = candle["timestamp"]
            old = self.db.execute(
                "SELECT features FROM candles WHERE symbol=? AND timeframe='1m' AND timestamp=?",
                (symbol, timestamp),
            ).fetchone()
            if old and old[0] != features:
                raise StateConflict("Previously observed closed candle changed")
            self.db.execute("INSERT OR IGNORE INTO candles VALUES (?,'1m',?,?)",
                            (symbol, timestamp, features))
        self.db.execute("""
            DELETE FROM candles WHERE symbol=? AND timeframe='1m' AND timestamp NOT IN (
                SELECT timestamp FROM candles WHERE symbol=? AND timeframe='1m'
                ORDER BY timestamp DESC LIMIT ?)
        """, (symbol, symbol, retain))
        self.db.execute("""
            DELETE FROM rd_observations WHERE symbol=? AND timestamp NOT IN (
                SELECT timestamp FROM candles WHERE symbol=? AND timeframe='1m')
        """, (symbol, symbol))

    def contiguous_history(self, symbol, end, limit, *, require_rd=False):
        rows = self.db.execute("""
            SELECT c.timestamp,c.features FROM candles c
            WHERE c.symbol=? AND c.timeframe='1m' AND c.timestamp<=?
            AND (?=0 OR EXISTS (SELECT 1 FROM rd_observations r
                WHERE r.symbol=c.symbol AND r.timestamp=c.timestamp))
            ORDER BY c.timestamp DESC LIMIT ?
        """, (symbol, end, int(require_rd), limit)).fetchall()
        result, expected = [], end
        for timestamp, features in rows:
            if timestamp != expected:
                break
            result.append({"symbol": symbol, "timestamp": timestamp,
                           **dict(zip(COLUMNS, json.loads(features)))})
            expected -= 60_000
        return result[::-1]

    def load_calibrations(self, bundle_id):
        return {symbol: json.loads(stats) for symbol, stats in self.db.execute(
            "SELECT symbol,stats FROM calibrations WHERE bundle_id=?", (bundle_id,))}

    def save_calibration(self, bundle_id, symbol, stats):
        self.db.execute("INSERT INTO calibrations VALUES (?,?,?)", (bundle_id, symbol, encode(stats)))

    def ingest_rd_provenance(self, symbol, observations):
        for observation in observations:
            timestamp, payload = observation["timestamp"], encode(observation)
            old = self.db.execute("SELECT provenance FROM rd_observations WHERE symbol=? AND timestamp=?",
                                  (symbol, timestamp)).fetchone()
            if old and old[0] != payload:
                raise StateConflict("RD observation provenance changed")
            self.db.execute("INSERT OR IGNORE INTO rd_observations VALUES (?,?,?)", (symbol, timestamp, payload))

    def load_stream_states(self, bundle_id):
        return {symbol: json.loads(payload) for symbol, payload in self.db.execute(
            "SELECT symbol,payload FROM stream_states WHERE bundle_id=?", (bundle_id,))}

    def save_stream_state(self, bundle_id, symbol, state):
        if state is not None:
            self.db.execute("INSERT OR REPLACE INTO stream_states VALUES (?,?,?)", (bundle_id, symbol, encode(state)))

    def get_prediction(self, bundle_id, symbol, end):
        row = self.db.execute("""
            SELECT input_hash,payload FROM predictions
            WHERE bundle_id=? AND symbol=? AND timeframe='1m' AND window_end=?
        """, (bundle_id, symbol, end)).fetchone()
        return (row[0], json.loads(row[1])) if row else None

    def latest_prediction_end(self, bundle_id, symbol):
        return self.db.execute("""
            SELECT MAX(window_end) FROM predictions
            WHERE bundle_id=? AND symbol=? AND timeframe='1m'
        """, (bundle_id, symbol)).fetchone()[0]

    def save_prediction(self, bundle_id, symbol, end, input_hash, payload):
        self.db.execute("INSERT INTO predictions VALUES (?,?,'1m',?,?,?)",
                        (bundle_id, symbol, end, input_hash, encode(payload)))

    def save_status(self, bundle_id, symbol, payload):
        self.db.execute("INSERT OR REPLACE INTO statuses VALUES (?,?,?)",
                        (bundle_id, symbol, encode(payload)))

    def set_health(self, payload):
        with self.transaction():
            self.db.execute("INSERT OR REPLACE INTO metadata VALUES ('health',?)", (encode(payload),))

    def latest_predictions(self, limit=100):
        rows = self.db.execute(
            "SELECT payload FROM predictions ORDER BY window_end DESC,symbol LIMIT ?", (limit,))
        return [json.loads(row[0]) for row in rows]

    def summary(self):
        summary = {table: self.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                   for table in ("candles", "predictions", "calibrations")}
        row = self.db.execute("SELECT value FROM metadata WHERE key='health'").fetchone()
        summary["health"] = json.loads(row[0]) if row else None
        summary["statuses"] = [json.loads(row[0]) for row in self.db.execute(
            "SELECT payload FROM statuses ORDER BY symbol")]
        return summary

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
