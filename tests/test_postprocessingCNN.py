# Проверки каузальности и совпадения потокового и пакетного режимов.
import unittest

import numpy as np

from src.models.postprocessingCNN import StateStabilizer, stabilize_series


# Вероятности трех классов с однозначным argmax.
P = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
MINUTE_MS = 60_000


class TestPostprocessing(unittest.TestCase):
    # Подтверждение должно быть последовательным, без ретроспективной замены классов.
    def test_confirmation(self):
        raw = np.array([0, 1, 0, 2, 2, 1, 1, 1])
        ts = np.arange(len(raw)) * MINUTE_MS
        expected = [0, 0, 0, 0, 2, 2, 1, 1]
        np.testing.assert_array_equal(stabilize_series(P[raw], ts, "confirm", 2), expected)

    # EMA с alpha=1 равна исходному прогнозу, при меньшем alpha возможна задержка.
    def test_ema(self):
        ts = np.arange(5) * MINUTE_MS
        raw = np.array([0, 2, 2, 2, 2])
        np.testing.assert_array_equal(stabilize_series(P[raw], ts, "ema", 1.0), raw)
        np.testing.assert_array_equal(stabilize_series(P[raw], ts, "ema", 0.25), [0, 0, 0, 2, 2])

    # Недостаточное преимущество нового класса не приводит к смене.
    def test_hysteresis(self):
        probs = np.array([[0.51, 0.49, 0], [0.46, 0.54, 0], [0.40, 0.60, 0]])
        ts = np.arange(len(probs)) * MINUTE_MS
        np.testing.assert_array_equal(stabilize_series(probs, ts, "hysteresis", 0.1), [0, 0, 1])

    # Новый сегмент начинается с argmax, без использования прошлого состояния.
    def test_gap(self):
        ts = np.array([0, 1, 66, 67]) * MINUTE_MS
        for method, param in [("confirm", 3), ("ema", 0.25), ("hysteresis", 1.0)]:
            with self.subTest(method=method):
                np.testing.assert_array_equal(
                    stabilize_series(P[[0, 0, 2, 2]], ts, method, param), [0, 0, 2, 2]
                )

    # Изменение будущих вероятностей не должно влиять на более ранние результаты.
    def test_causality_and_stream(self):
        rng = np.random.default_rng(42)
        probs = rng.dirichlet(np.ones(3), size=100)
        ts = np.arange(100) * MINUTE_MS
        ts[50:] += 64 * MINUTE_MS
        shifted = probs.copy()
        shifted[70:] = P[2]
        for method, param in [
            ("none", None), ("confirm", 2), ("confirm", 3),
            ("ema", 0.25), ("ema", 0.5), ("ema", 0.75),
            ("hysteresis", 0.05), ("hysteresis", 0.1), ("hysteresis", 0.2),
        ]:
            with self.subTest(method=method, param=param):
                expected = stabilize_series(probs, ts, method, param)
                changed = stabilize_series(shifted, ts, method, param)
                np.testing.assert_array_equal(expected[:70], changed[:70])
                stabilizer = StateStabilizer(method, param)
                streamed = np.array([stabilizer.update(t, p) for t, p in zip(ts, probs)]) + 1
                np.testing.assert_array_equal(expected, streamed)

    # Повторное и обратное время не считается новым минутным прогнозом.
    def test_timestamp_validation(self):
        stabilizer = StateStabilizer("confirm", 2)
        stabilizer.update(0, P[0])
        with self.assertRaises(ValueError):
            stabilizer.update(0, P[1])
        with self.assertRaises(ValueError):
            stabilizer.update(1, P[1])
        with self.assertRaises(ValueError):
            stabilize_series(P[:2], np.array([MINUTE_MS, 0]), "none")


if __name__ == "__main__":
    unittest.main()
