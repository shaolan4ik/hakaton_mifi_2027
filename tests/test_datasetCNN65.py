# Проверка временной привязки CNN65 и сохранения поведения старого CNN.
import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.data.datasetCNN import DatasetCNN, MINUTE_MS, fit_train_normalizer, load_config

START = int(pd.Timestamp("2026-10-01 11:00", tz="UTC").value // 1_000_000)      # Открытие первой свечи в мс.
TRAIN_END = int(pd.Timestamp("2026-10-16", tz="UTC").value // 1_000_000)         # Правая граница train в мс.


# Синтетический инструмент для проверки без реальных данных и обучения.
class TestDatasetCNN65(unittest.TestCase):

    # Отдельная временная папка и настройки для каждого теста.
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "combined/train/symbol=SYN.csv.gz"
        self.path.parent.mkdir(parents=True)
        self.config = load_config()
        self.config["data_dir"] = "combined"
        self.config.pop("labels_dir", None)
        self.config.pop("label_alignment", None)
        self.config["split_config"] = "split.json"
        self.config["model_name"] = "cnn1d"
        self.config["window_size"] = 64
        self.config["forecast_horizon"] = 1
        self.config["label_horizon"] = 10
        self.config["train_stride"] = 1
        self.config["use_rd"] = False
        self.config["normalization"]["mode"] = "robust"
        with (self.root / "split.json").open("w", encoding="utf-8") as f:
            json.dump({"minute_ms": MINUTE_MS, "purge_bars": 11, "embargo_bars": 22,
                       "splits": {"train": {"start": "2026-10-01", "end": "2026-10-16"}}}, f)

    # Синтетическая таблица E: y зависит от номера строки, задержка H + 1.
    def write_data(self, minutes, start=START):
        minutes = np.asarray(minutes, dtype=np.int64)                          # Номера минут относительно start.
        ts = start + minutes * MINUTE_MS                                       # Время открытия свечи.
        price = 100.0 + minutes * 0.01                                         # Искусственная изменяющаяся цена.
        df = pd.DataFrame({
            "timestamp": ts, "symbol": "SYN", "rd_value": minutes % 7,
            "open": price, "high": price, "low": price, "close": price,
            "volume": minutes + 1, "signal_barrier": "not_a_feature",
            "label": minutes % 3 - 1, "variant": "E", "is_labeled": True,
            "label_available_at": ts + 11 * MINUTE_MS, "available_after_bars": 11,
        })
        df.to_csv(self.path, index=False)
        return df

    # Один нормализатор только по train, одинаковый для обеих привязок.
    def scaler(self):
        return fit_train_normalizer(self.config, root=self.root)

    # Создание Dataset для запрошенной привязки, без изменения базового config.
    def dataset(self, scaler, target_row=False):
        config = copy.deepcopy(self.config)
        if target_row:
            config["model_name"] = "cnn65"
            config["label_alignment"] = "target_row"
        return DatasetCNN(config, "train", scaler, root=self.root)

    # Одинаковое входное окно и разные строки y, точность времени доступности.
    def test_target_row_and_legacy(self):
        self.write_data(range(85))
        scaler = self.scaler()
        old = self.dataset(scaler)
        new = self.dataset(scaler, True)
        self.assertEqual(len(old), 21)
        self.assertEqual(len(new), 11)
        self.assertEqual(old.metadata(0)["label_timestamp"], START + 54 * MINUTE_MS)
        self.assertEqual(new.metadata(0)["label_timestamp"], START + 64 * MINUTE_MS)
        self.assertEqual(new.metadata(0)["target_timestamp"], START + 64 * MINUTE_MS)
        self.assertEqual(new.metadata(0)["label_available_at"], START + 75 * MINUTE_MS)
        self.assertEqual(new.metadata(0)["window_end"], START + 63 * MINUTE_MS)
        self.assertEqual(old.metadata(0)["label"], -1)
        self.assertEqual(new.metadata(0)["label"], 0)
        np.testing.assert_array_equal(old[0][0], new[0][0])
        self.assertEqual(new[0][0].shape, (5, 64))

    # Одинаковый выбор y для всех четырех вариантов признаков и нормализации.
    def test_four_configurations(self):
        df = self.write_data(range(85))
        for mode in ("robust", "relative_robust"):
            for use_rd in (False, True):
                with self.subTest(mode=mode, use_rd=use_rd):
                    self.config["normalization"]["mode"] = mode
                    self.config["use_rd"] = use_rd
                    scaler = self.scaler()
                    before = self.dataset(scaler, True)
                    self.assertEqual(len(before), 11)
                    self.assertEqual(before.metadata(0)["label"], 0)
                    self.assertEqual(before[0][0].shape, (5 + int(use_rd), 64))
                    # Запрещенная колонка не влияет на нормализацию или отбор.
                    df["signal_barrier"] = np.arange(len(df)) * 1000000
                    df.to_csv(self.path, index=False)
                    after_scaler = self.scaler()
                    after = self.dataset(after_scaler, True)
                    self.assertEqual(scaler.stats, after_scaler.stats)
                    for i in range(len(before)):
                        self.assertEqual(before.metadata(i), after.metadata(i))
                        np.testing.assert_array_equal(before[i][0], after[i][0])

    # Окна не пересекают разрывы, а для CNN65 весь интервал E существует.
    def test_gap(self):
        self.write_data(list(range(70)) + list(range(73, 153)))
        data = self.dataset(self.scaler(), True)
        self.assertEqual(len(data), 6)
        self.assertEqual(data.metadata(0)["window_start"], START + 73 * MINUTE_MS)

    # Отсутствие метки внутри входа не мешает; отсутствие y исключает окно.
    def test_missing_labels(self):
        df = self.write_data(range(85))
        df.loc[[2, 64], "is_labeled"] = False
        df.to_csv(self.path, index=False)
        data = self.dataset(self.scaler(), True)
        self.assertEqual(len(data), 10)
        self.assertEqual(data.metadata(0)["label_timestamp"], START + 65 * MINUTE_MS)
        self.assertEqual(data.metadata(0)["window_start"], START + MINUTE_MS)

    # При сохраненном нормализаторе изменение будущих признаков не меняет X.
    def test_no_future_features(self):
        df = self.write_data(range(85))
        scaler = self.scaler()
        before = self.dataset(scaler, True)[0][0].copy()
        df.loc[64:, ["open", "high", "low", "close", "volume"]] *= 10
        df.to_csv(self.path, index=False)
        after = self.dataset(scaler, True)[0][0]
        np.testing.assert_array_equal(before, after)

    # Метка должна иметь исходную задержку H + 1 и точное время доступности.
    def test_invalid_availability(self):
        df = self.write_data(range(85))
        df.loc[64, "label_available_at"] += MINUTE_MS
        df.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "availability mismatch"):
            self.dataset(self.scaler(), True)

    # Purge 11 исключает последнюю строку y, доступную ровно на границе train.
    def test_purge(self):
        self.write_data(range(85), start=TRAIN_END - 85 * MINUTE_MS)
        data = self.dataset(self.scaler(), True)
        self.assertEqual(len(data), 10)
        self.assertEqual(data.metadata(-1)["label_timestamp"], TRAIN_END - 12 * MINUTE_MS)
        self.assertEqual(data.metadata(-1)["label_available_at"], TRAIN_END - MINUTE_MS)

    # Ошибочная конфигурация CNN65 не должна молча выбрать старую привязку.
    def test_missing_alignment(self):
        self.write_data(range(85))
        scaler = self.scaler()
        self.config["model_name"] = "cnn65"
        with self.assertRaisesRegex(ValueError, "requires label_alignment"):
            DatasetCNN(self.config, "train", scaler, root=self.root)


if __name__ == "__main__":
    unittest.main()
