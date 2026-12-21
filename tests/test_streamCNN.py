# Проверки управления состоянием CNN в потоке нескольких инструментов.
import unittest

import numpy as np

from src.models.postprocessingCNN import StreamPostprocessor, stabilize_series


MINUTE_MS = 60_000
P_DOWN = np.array([0.8, 0.1, 0.1])                                             # Исходный класс -1
P_UP = np.array([0.1, 0.1, 0.8])                                               # Исходный класс 1


class TestStreamCNN(unittest.TestCase):
    # Повторный запрос не считается вторым подтверждением смены.
    def test_duplicate_confirmation(self):
        processor = StreamPostprocessor("confirm", 2)
        self.assertEqual(processor.update("A", 0, P_DOWN), -1)
        self.assertEqual(processor.update("A", MINUTE_MS, P_UP), -1)
        self.assertEqual(processor.update("A", MINUTE_MS, P_UP), -1)
        self.assertEqual(processor.update("A", 2 * MINUTE_MS, P_UP), 1)

    # Повторный запрос не добавляет второй раз одни вероятности в EMA.
    def test_duplicate_ema(self):
        processor = StreamPostprocessor("ema", 0.5)
        self.assertEqual(processor.update("A", 0, P_DOWN), -1)
        self.assertEqual(processor.update("A", MINUTE_MS, P_UP), -1)
        self.assertEqual(processor.update("A", MINUTE_MS, P_UP), -1)
        self.assertEqual(processor.update("A", 2 * MINUTE_MS, P_UP), 1)

    # Прогноз другого инструмента не меняет историю текущего.
    def test_symbols(self):
        processor = StreamPostprocessor("confirm", 2)
        self.assertEqual(processor.update("A", 0, P_DOWN), -1)
        self.assertEqual(processor.update("B", 0, P_UP), 1)
        self.assertEqual(processor.update("A", MINUTE_MS, P_UP), -1)
        self.assertEqual(processor.update("B", MINUTE_MS, P_DOWN), 1)

    # После пропуска минуты или явного сброса начинается новая история.
    def test_gap_and_reset(self):
        processor = StreamPostprocessor("confirm", 3)
        processor.update("A", 0, P_DOWN)
        self.assertEqual(processor.update("A", 2 * MINUTE_MS, P_UP), 1)
        processor.reset("A")
        self.assertEqual(processor.update("A", 3 * MINUTE_MS, P_DOWN), -1)
        processor.reset()
        self.assertEqual(processor.update("A", 0, P_UP), 1)

    # Пересмотренная свеча или старый запрос не должны менять историю.
    def test_conflicting_request(self):
        processor = StreamPostprocessor("confirm", 2)
        processor.update("A", 0, P_DOWN)
        processor.update("A", MINUTE_MS, P_UP)
        with self.assertRaises(ValueError):
            processor.update("A", MINUTE_MS, P_DOWN)
        with self.assertRaises(ValueError):
            processor.update("A", 0, P_DOWN)
        self.assertEqual(processor.update("A", 2 * MINUTE_MS, P_UP), 1)

    # В отключенном режиме предсказание зависит только от текущих вероятностей.
    def test_raw(self):
        processor = StreamPostprocessor()
        self.assertEqual(processor.update("A", MINUTE_MS, P_DOWN), -1)
        self.assertEqual(processor.update("A", 0, P_UP), 1)

    # Сравнение с исторической оценкой при нескольких разрывах потока.
    def test_batch_equivalence(self):
        rng = np.random.default_rng(42)
        p = rng.dirichlet(np.ones(3), size=500).astype(np.float32)               # Синтетические вероятности
        ts = np.r_[np.arange(250), np.arange(300, 550)] * MINUTE_MS             # Один разрыв
        for method, parameter in [("ema", 0.5), ("hysteresis", 0.2), ("confirm", 2)]:
            with self.subTest(method=method):
                stream = StreamPostprocessor(method, parameter)
                got = np.array([stream.update("A", t, row) for t, row in zip(ts, p)])
                expected = stabilize_series(p, ts, method, parameter).astype(int) - 1
                np.testing.assert_array_equal(got, expected)


if __name__ == "__main__":
    unittest.main()
