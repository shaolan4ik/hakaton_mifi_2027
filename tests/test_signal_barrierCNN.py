# Аудит независимости CNN от signal_barrier на искусственных данных.
import csv
import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.datasetCNN import DatasetCNN, fit_train_normalizer, load_config, read_candles
from src.data.expand_variant_e import RAW_COLUMNS, LABEL_COLUMNS, merge_symbol, date_ms
from src.data.verify_combinedCNN import compare_datasets


ROOT = Path(__file__).resolve().parents[1]                                      # Корень репозитория


# Проверка без реальных свечей и без запуска обучения.
class SignalBarrierAudit(unittest.TestCase):

    def test_feature_allowlist_and_invariance(self):
        config = load_config(ROOT / "configs/cnn_config.json")                  # Настройки окна и класса
        config["data_dir"] = "combined"
        config.pop("labels_dir", None)
        config["split_config"] = "split.json"
        config["forecast_horizon"] = 1
        config["window_size"] = 64
        config["train_stride"] = 1
        config["val_stride"] = 1

        with TemporaryDirectory() as temp:
            root = Path(temp)                                                   # Изолированная временная папка
            periods = {
                "train": {"start": "2026-10-01", "end": "2026-10-16"},
                "val": {"start": "2026-10-16", "end": "2026-10-23"},
                "test": {"start": "2026-10-23", "end": "2026-10-28"},
            }
            with (root / "split.json").open("w", encoding="utf-8") as f:
                json.dump({"minute_ms": 60000, "splits": periods,
                           "purge_bars": 11, "embargo_bars": 22}, f)

            combined_files = []
            for split in ("train", "val"):
                raw = root / split / "SYN.csv"
                labels = root / split / "symbol=SYN.csv.gz"
                combined = root / "combined" / split / "symbol=SYN.csv.gz"
                raw.parent.mkdir()
                combined.parent.mkdir(parents=True)
                start = date_ms(periods[split]["start"])                         # Начало выборки в мс
                end = date_ms(periods[split]["end"])

                # Два непрерывных сегмента с разрывом, часть меток отсутствует.
                minutes = list(range(100)) + list(range(103, 190))
                with (raw.open("w", newline="", encoding="utf-8") as rf,
                      gzip.open(labels, "wt", newline="", encoding="utf-8") as lf):
                    rw, lw = csv.writer(rf), csv.writer(lf)
                    rw.writerow(RAW_COLUMNS)
                    lw.writerow(LABEL_COLUMNS)
                    for i in minutes:
                        ts = start + i * 60_000                                 # Время свечи
                        price = 1 + (i % 9) * 0.01                              # Искусственная цена
                        rw.writerow([ts, "SYN", i % 7, price, price, price,
                                     price, i % 8, "original"])
                        if i % 17 != 0:                                         # Отсутствующая строка E
                            lw.writerow(["SYN", ts, price, i % 3 - 1, "E", 0.3,
                                         1, 1, 0, ts + 11 * 60_000, 11, True])

                merge_symbol(raw, labels, combined, "SYN", (start, end), 60000)
                combined_files.append(combined)

            # Проверка двух наборов признаков и двух режимов нормализации.
            for mode in ("robust", "relative_robust"):
                for rd in (False, True):
                    with self.subTest(mode=mode, rd=rd):
                        config["normalization"]["mode"] = mode
                        config["use_rd"] = rd
                        reference_scaler = fit_train_normalizer(config, root=root)
                        reference = {
                            split: DatasetCNN(config, split, reference_scaler, root=root)
                            for split in ("train", "val")
                        }

                        # Только тест аудита: изменение запрещенной колонки
                        # при неизменных разрешенных признаках и метках.
                        # Пустые, числовые и строковые значения не должны влиять на выборку.
                        for path in combined_files:
                            with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
                                table = list(csv.reader(f))
                            idx = table[0].index("signal_barrier")
                            for i, row in enumerate(table[1:]):
                                row[idx] = ["", "NaN", "text", str(10**12 + i)][i % 4]
                            with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
                                csv.writer(f).writerows(table)

                        scaler = fit_train_normalizer(config, root=root)
                        self.assertEqual(reference_scaler.stats, scaler.stats)
                        for split in ("train", "val"):
                            result = DatasetCNN(config, split, scaler, root=root)
                            compare_datasets(reference[split], result, split)

                        # Сброс синтетической колонки перед следующим подтестом.
                        for path in combined_files:
                            with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
                                table = list(csv.reader(f))
                            idx = table[0].index("signal_barrier")
                            for row in table[1:]:
                                row[idx] = "original"
                            with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
                                csv.writer(f).writerows(table)

                        # Явная попытка включить запрещенное поле должна завершаться ошибкой.
                        with self.assertRaises(ValueError):
                            read_candles(combined_files[0],
                                         (*scaler.feature_columns, "signal_barrier"))


if __name__ == "__main__":
    unittest.main()
