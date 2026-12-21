"""Persistent history must deduplicate, reject revisions and retain gap information."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.service.state import StateConflict, StateStore


def candles(minutes):
    return [{"symbol": "NEW", "timestamp": i * 60_000, "rd_value": float(i),
             "open": 10., "high": 11., "low": 9., "close": 10.5, "volume": 2.}
            for i in minutes]


class StateTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "state.sqlite3"
        self.store = StateStore(self.path, mode="replay")
        self.addCleanup(lambda: self.store.close())

    def test_overlap_deduplication_and_restart(self):
        with self.store.transaction():
            self.store.ingest("NEW", candles(range(64)), retain=1440)
        with self.store.transaction():
            self.store.ingest("NEW", candles(range(2, 66)), retain=1440)
        self.assertEqual(self.store.summary()["candles"], 66)
        self.store.close()
        self.store = StateStore(self.path, mode="replay")
        history = self.store.contiguous_history("NEW", 65 * 60_000, limit=1440)
        self.assertEqual((len(history), history[0]["timestamp"]), (66, 0))

    def test_gap_is_not_filled_and_retention_is_bounded(self):
        with self.store.transaction():
            self.store.ingest("NEW", candles(range(64)), retain=64)
            self.store.ingest("NEW", candles(range(80, 144)), retain=64)
        self.assertEqual(self.store.summary()["candles"], 64)
        self.assertEqual(len(self.store.contiguous_history("NEW", 143 * 60_000, 1440)), 64)

    def test_revision_rolls_back_entire_batch(self):
        with self.store.transaction():
            self.store.ingest("NEW", candles(range(64)), retain=1440)
        changed = candles(range(2, 66))
        changed[2]["close"] = 10.6
        with self.assertRaises(StateConflict):
            with self.store.transaction():
                self.store.ingest("NEW", changed, retain=1440)
        self.assertEqual(self.store.summary()["candles"], 64)

    def test_mode_is_persistent(self):
        self.store.close()
        with self.assertRaises(ValueError):
            StateStore(self.path, mode="live")


if __name__ == "__main__":
    unittest.main()
