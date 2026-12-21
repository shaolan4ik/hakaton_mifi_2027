"""Contract checks for the extracted Variant E generator."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.labels.generate_variant_e import MINUTE_MS, hysteresis_labels, make_labels


class VariantEChecks(unittest.TestCase):
    def test_hysteresis_holds_state_until_exit_and_resets_after_gap(self):
        returns = np.array([.3, .1, -.1, 0., -.3, -.1, .1, np.nan, .1, .3])
        expected = [1., 1., 1., 0., -1., -1., -1., np.nan, 0., 1.]
        np.testing.assert_equal(hysteresis_labels(returns, .2, .08), expected)

    def fixture(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "configs/variant_e.json").read_text(encoding="utf-8"))
        config["horizon"] = 2
        start = int(pd.Timestamp("2026-10-01", tz="UTC").value // 1_000_000)
        closes = [100., 101., 102., 103., 105., 106., 107.]
        frame = pd.DataFrame({"timestamp": start + np.array([0, 1, 2, 3, 5, 6, 7]) * MINUTE_MS,
                              "close": closes, "high": closes, "low": closes, "volume": 1.})
        return config, start, frame

    def test_missing_future_bar_prevents_label_and_availability_is_close_time(self):
        config, start, frame = self.fixture()
        rows, delta, _, fallback = make_labels("CHECK", frame, config)
        np.testing.assert_equal(rows["label"].to_numpy(), [1., 1., np.nan, np.nan, 1., np.nan, np.nan])
        self.assertEqual(rows.iloc[0].label_available_at, start + 3 * MINUTE_MS)
        self.assertTrue(fallback)
        self.assertEqual(delta, .2)

    def test_rd_barrier_and_existing_labels_do_not_affect_generation(self):
        config, _, frame = self.fixture()
        before = make_labels("CHECK", frame, config)[0]
        frame["rd_value"] = "untrusted"
        frame["signal_barrier"] = [99, -99, 10, 0, 5, 4, 3]
        frame["label"] = -1
        after = make_labels("CHECK", frame, config)[0]
        pd.testing.assert_frame_equal(before, after)


if __name__ == "__main__":
    unittest.main()
