# Проверка эквивалентности прежнего и расширенного DatasetCNN без обучения модели.
import argparse
import importlib.util
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

from src.data.datasetCNN import DatasetCNN, fit_train_normalizer, load_config


ROOT = Path(__file__).resolve().parents[2]                                      # Корень репозитория


# Загрузка сохраненной старой реализации из резервной копии.
def load_legacy_module(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    name = "_legacy_datasetCNN"                                                 # Имя временного модуля
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module                                                  # Регистрация требуется для dataclass
    spec.loader.exec_module(module)
    return module


# Сравнение массивов с указанием места расхождения.
def require_equal(left, right, description):
    if not np.array_equal(left, right):
        raise ValueError(f"Different arrays: {description}")


# Сравнение всех допустимых окон, включая порядок, метки и входные признаки.
def compare_datasets(old, new, split):
    if len(old) != len(new) or old.candidate_count != new.candidate_count:
        raise ValueError(f"Different number of windows: {split}")
    if old.offsets != new.offsets or old.skipped_new_symbols != new.skipped_new_symbols:
        raise ValueError(f"Different index structure or skipped symbols: {split}")
    if old.symbols_without_windows != new.symbols_without_windows:
        raise ValueError(f"Different instruments without windows: {split}")
    require_equal(old.class_counts, new.class_counts, f"{split}: class counts")

    # Полное сравнение компактных блоков вместо копирования миллионов окон.
    # Равенство timestamps, features, ends и targets гарантирует одинаковые срезы
    # и целевые классы при неизменной реализации __getitem__.
    for a, b in zip(old.blocks, new.blocks, strict=True):
        if a.symbol != b.symbol:
            raise ValueError(f"Different symbol order: {split}: {a.symbol}, {b.symbol}")
        for name in ("timestamps", "features", "ends", "targets"):
            require_equal(getattr(a, name), getattr(b, name), f"{split}/{a.symbol}/{name}")

    # Дополнительная проверка фактического извлечения первого и последнего окна.
    for index in (0, len(new) - 1):
        old_x, old_y = old[index]                                               # Вход и целевой класс до миграции
        new_x, new_y = new[index]                                               # Вход и целевой класс после миграции
        require_equal(old_x, new_x, f"{split}/X/{index}")
        if old_y != new_y or old.metadata(index) != new.metadata(index):
            raise ValueError(f"Different metadata or target: {split}/{index}")

    print(f"{split.upper()}: {len(new):,} окон, {len(new.blocks)} инструментов")
    print("Классы:", dict(zip(new.class_values.tolist(), new.class_counts.tolist())))
    print("Непрерывность, входы, метки и порядок окон совпадают.")


# Проверка train и val на старых и новых источниках.
def verify(config, legacy_module, legacy_labels, root=ROOT, legacy_raw="data/splits"):
    root = Path(root)
    old_config = deepcopy(config)                                               # Те же настройки эксперимента
    old_config["data_dir"] = str(legacy_raw)                                       # Старые отдельные свечи
    old_config["labels_dir"] = str(legacy_labels)                                # Старые метки из резервной копии

    old_normalizer = legacy_module.fit_train_normalizer(old_config, root=root)
    new_normalizer = fit_train_normalizer(config, root=root)
    if (old_normalizer.feature_columns != new_normalizer.feature_columns or
            old_normalizer.stats != new_normalizer.stats):
        raise ValueError("Train normalization coefficients differ")
    print(f"Нормализация train: {len(new_normalizer.stats)} инструментов, точное совпадение")

    for split in ("train", "val"):
        old = legacy_module.DatasetCNN(old_config, split, old_normalizer, root=root)
        new = DatasetCNN(config, split, new_normalizer, root=root)
        compare_datasets(old, new, split)
        # Удаление блоков предыдущей выборки перед чтением следующей.
        del old, new

    print("Проверка эквивалентности успешно завершена. Test не использован.")


# Запуск проверки после замены файлов CNN и конфигурации.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cnn_config.json")
    parser.add_argument("--legacy-module", default="../data/datasetCNN_before_expansion.py")
    parser.add_argument("--legacy-labels", default="../data/labels/variant_e_split_v1_backup")
    parser.add_argument("--legacy-raw", default="../xakaton_archive/data/splits") # Архив разделенных свечей
    args = parser.parse_args()
    legacy_module = load_legacy_module((ROOT / args.legacy_module).resolve())      # Старая реализация
    config = load_config(ROOT / args.config)                                     # Новая конфигурация
    verify(config, legacy_module, (ROOT / args.legacy_labels).resolve(),
           legacy_raw=(ROOT / args.legacy_raw).resolve())


if __name__ == "__main__":
    main()
