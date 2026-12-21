# Подготовка выборок CNN из разделенных свечей и меток E без хранения всех окон в памяти.
import argparse
import json
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.normalizationCNN import SymbolNormalizer, OHLCV


ROOT = Path(__file__).resolve().parents[2]                                     # Корень репозитория: два уровня выше папки src/data.
MINUTE_MS = 60_000                                                             # Длительность минутной свечи в миллисекундах: 60 * 1000.
SPLITS = ("train", "val", "test")                                              # Допустимые названия выборок.


# Чтение JSON-конфигурации CNN по заданному пути. Результат - словарь параметров.
def load_config(path=ROOT / "configs/cnn_config.json"):
    with (ROOT / path).open(encoding="utf-8") as f:
        return json.load(f)


# Путь к единому датасету. В старом config.json обученной модели
# labels_dir указывает на прежнюю папку E, в которой теперь расширенные файлы.
def combined_dir(config, root=ROOT):
    directory = config["labels_dir"] if "labels_dir" in config else config["data_dir"]
    return Path(root) / directory                                               # Корень единого набора Variant E


# Код инструмента из имени файла symbol=CODE.csv.gz.
def symbol_from_path(path):
    name = path.name
    if not name.startswith("symbol=") or not name.endswith(".csv.gz"):
        raise ValueError(f"Invalid combined dataset filename: {path}")
    symbol = name[len("symbol="):-len(".csv.gz")]                               # Имя без префикса и расширения
    if not symbol:
        raise ValueError(f"Empty symbol: {path}")
    return symbol


# Стабильный список файлов одного сплита; имена сохраняют старый порядок инструментов.
def combined_paths(config, split, root=ROOT):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    directory = combined_dir(config, root) / split                              # Папка train, val или test
    paths = sorted(directory.glob("symbol=*.csv.gz"))                           # Один gzip на инструмент
    if not paths:
        raise FileNotFoundError(f"No combined files: {directory}")
    return paths


# Путь к файлу единого датасета выбранного инструмента.
def combined_path(config, split, symbol, root=ROOT):
    return combined_dir(config, root) / split / f"symbol={symbol}.csv.gz"


# Чтение свечей одного инструмента с проверкой структуры времени и входных признаков.
def read_candles(path, feature_columns):
    # Явный разрешенный набор признаков, без автоматического выбора числовых колонок.
    # Запрещенные и служебные поля разметки нельзя передать в CNN даже через конфигурацию.
    feature_columns = tuple(feature_columns)                                    # Фиксированный порядок каналов
    if feature_columns not in (OHLCV, ("rd_value", *OHLCV)):
        raise ValueError(f"Unsupported CNN input columns: {feature_columns}")

    columns = ["timestamp", "symbol", *feature_columns]                        # Служебные столбцы для сопоставления и выбранные признаки CNN.
    df = pd.read_csv(path, usecols=columns, dtype={"symbol": str})             # Таблица только нужных признаков, без signal_barrier; symbol читается как строка.
    symbol = symbol_from_path(path)                                             # Код инструмента из имени gzip
    # Пустой файл или строки другого инструмента не подходят для построения окон.
    if df.empty or not df["symbol"].eq(symbol).all():
        raise ValueError(f"Invalid symbol or empty file: {path}")

    ts = df["timestamp"].to_numpy(dtype=np.int64)                              # Вектор времени открытия свечей в мс, тип int64.
    values = df[list(feature_columns)].to_numpy(dtype=np.float64)              # Матрица признаков: (число свечей, число признаков), исходная точность float64.
    # Разности времени должны быть положительными, каждая метка кратна одной минуте.
    if np.any(np.diff(ts) <= 0) or np.any(ts % MINUTE_MS != 0):
        raise ValueError(f"Invalid timestamps: {path}")
    # NaN и бесконечности не допускаются на входе нормализатора.
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite input features: {path}")
    return ts, values                                                          # Время и матрица признаков в одинаковом порядке строк.


# Расчет параметров нормализации отдельно по каждому инструменту и только на train.
def fit_train_normalizer(config, symbols=None, root=ROOT):
    p = config["normalization"]                                                # Параметры режима нормализации из конфигурации.
    # Нормализатор с выбранной схемой признаков и настройками калибровки.
    normalizer = SymbolNormalizer(
        mode=p["mode"],                                                        # Режим robust или relative_robust.
        use_rd=config["use_rd"],                                               # Признак включения RD во входные данные.
        epsilon=p["epsilon"],                                                  # Порог малого IQR: при IQR <= epsilon используется запасной масштаб.
        new_symbol_warmup_minutes=p["new_symbol_warmup_minutes"],              # Длина накопления истории для калибровки нового инструмента.
    )
    # В этой реализации поддерживаются только индивидуальные параметры инструментов.
    if p["scope"] != "per_symbol":
        raise ValueError("Only per_symbol normalization is supported")

    paths = combined_paths(config, "train", root)                               # Файлы расширенной разметки train
    if symbols is not None:
        paths = [p for p in paths if symbol_from_path(p) in symbols]            # Ограничение списка заданным набором кодов инструментов.
    if not paths:
        raise FileNotFoundError("No selected training symbols in combined dataset")

    for path in paths:
        ts, values = read_candles(path, normalizer.feature_columns)            # Время и исходные признаки одного инструмента.
        normalizer.fit_train_symbol(symbol_from_path(path), values, ts)         # Расчет медианы и масштаба из train без использования val или test.
    return normalizer                                                          # Обученный нормализатор со словарем статистики по инструментам.


# Расчет временных границ свечей и допустимых меток для заданной выборки.
def split_bounds(config, split, root):
    with (root / config["split_config"]).open(encoding="utf-8") as f:
        cfg = json.load(f)                                                     # Конфигурация разделения данных.
    # Проверка соответствия шага данных минутным свечам.
    if cfg["minute_ms"] != MINUTE_MS:
        raise ValueError("Expected one-minute bars")

    period = cfg["splits"][split]                                              # Даты начала и конца выбранного интервала.
    start = pd.Timestamp(period["start"], tz="UTC").value // 1_000_000         # Начало выборки UTC: наносекунды / 1000000 для перевода в мс.
    end = pd.Timestamp(period["end"], tz="UTC").value // 1_000_000             # Исключающая правая граница выборки UTC в мс.

    # Purge и embargo применяются к timestamp строки разметки.
    # Левая граница меток: начало + embargo для val и test, без embargo для train.
    label_start = start + (cfg["embargo_bars"] * MINUTE_MS if split != "train" else 0)
    # Правая граница меток: конец - purge для train и val, без purge для test.
    label_end = end - (cfg["purge_bars"] * MINUTE_MS if split != "test" else 0)
    return start, end, label_start, label_end                                  # Границы свечей и отдельные границы допустимого timestamp метки.


# Хранилище массивов одного инструмента и индексов его допустимых окон.
@dataclass
class SymbolWindows:
    symbol: str                                                                # Код инструмента.
    timestamps: np.ndarray                                                     # Вектор времени свечей в мс.
    features: np.ndarray                                                       # Матрица признаков свечей (N, C), N - свечи, C - признаки.
    ends: np.ndarray                                                           # Индексы последних входных свечей допустимых окон.
    targets: np.ndarray                                                        # Индексы целевых классов в том же порядке, что ends.


# Dataset для DataLoader: поиск окна по глобальному индексу и выдача X, y по запросу.
class DatasetCNN:
    """Map-style Dataset для PyTorch DataLoader, без копирования всех окон."""

    # Загрузка одной выборки с готовым нормализатором и отбором допустимых обучающих примеров.
    def __init__(self, config, split, normalizer, symbols=None, root=ROOT):
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")

        root = Path(root)                                                      # Корневой путь в формате Path для соединения с относительными путями.
        self.split = split                                                     # Название обрабатываемой выборки.
        self.normalizer = normalizer                                           # Нормализатор с коэффициентами по train.
        self.window_size = int(config["window_size"])                          # Число последовательных входных свечей.
        self.forecast_horizon = int(config["forecast_horizon"])                # Число минут от последней входной до прогнозируемой свечи.
        self.label_horizon = int(config["label_horizon"])                      # Длительность интервала разметки E в минутах.
        self.label_alignment = config.get("label_alignment", "interval_end")   # Старый CNN: конец E; CNN65: строка прогнозируемой свечи.
        if self.label_alignment not in ("interval_end", "target_row"):
            raise ValueError(f"Unknown label_alignment: {self.label_alignment}")
        if config.get("model_name") == "cnn65" and self.label_alignment != "target_row":
            raise ValueError("CNN65 requires label_alignment=target_row")
        self.stride = int(config[f"{split}_stride"])                           # Шаг между началами соседних входных окон в свечах.
        # Допустимые исходные значения классов в порядке индексов CNN.
        self.class_values = np.asarray(config["class_values"], dtype=np.int64)

        w, h, H = self.window_size, self.forecast_horizon, self.label_horizon  # Короткие обозначения: w - длина окна, h - горизонт прогноза, H - горизонт метки.
        # Положительные размеры и шаг. H <= w + h - 1 не дает началу метки выйти за начало окна.
        if min(w, h, H, self.stride) < 1:
            raise ValueError("Invalid window, horizon or stride")
        if self.label_alignment == "interval_end" and H > w + h - 1:
            raise ValueError("Label interval starts before input history")
        # Смещение строки с y от последней входной свечи, в минутах.
        # Старый CNN: h - H; CNN65: h, метка находится в прогнозируемой строке.
        self.label_offset = h - H if self.label_alignment == "interval_end" else h
        self.confirmation_offset = self.label_offset + H                      # Смещение последней свечи подтверждения от конца входа.
        # Фиксированный порядок классов необходим для соответствия меток индексам 0, 1, 2.
        if self.class_values.tolist() != [-1, 0, 1]:
            raise ValueError("Expected label classes [-1, 0, 1]")
        # Проверка одинакового набора признаков и режима нормализации в конфигурации и нормализаторе.
        if (normalizer.use_rd != config["use_rd"] or
                normalizer.mode != config["normalization"]["mode"]):
            raise ValueError("Normalizer and config mismatch")

        self.blocks = []                                                       # Список блоков SymbolWindows инструментов с допустимыми окнами.
        self.offsets = [0]                                                     # Накопленные границы глобальных индексов окон, включая 0 и общую длину.
        self.class_counts = np.zeros(3, dtype=np.int64)                        # Счетчики примеров классов 0, 1, 2.
        self.skipped_new_symbols = []                                          # Инструменты val/test без коэффициентов нормализации по train.
        self.symbols_without_windows = []                                      # Инструменты, в которых после всех проверок не осталось окон.
        self.candidate_count = 0                                               # Число окон до отбора по границам меток и их доступности.

        paths = combined_paths(config, split, root)                             # Единые файлы текущей выборки
        if symbols is not None:
            paths = [p for p in paths if symbol_from_path(p) in symbols]        # Отбор инструментов из заданного набора для ограниченного запуска.
        if not paths:
            raise FileNotFoundError(f"No selected symbols in {split}")

        bounds = split_bounds(config, split, root)                             # Временные границы свечей и меток выбранной выборки.
        for path in paths:
            symbol = symbol_from_path(path)                                     # Код инструмента из имени gzip
            # Для train отсутствие статистики является ошибкой, для val/test новый инструмент пропускается.
            if symbol not in normalizer.stats:
                if split == "train":
                    raise ValueError(f"Missing train normalizer: {symbol}")
                self.skipped_new_symbols.append(symbol)                        # Учет инструмента без коэффициентов train для отдельной оценки.
                continue

            ts, values = read_candles(path, normalizer.feature_columns)        # Вектор времени и исходная матрица признаков в порядке строк CSV.
            # Компактный блок признаков, индексов окон и целевых классов.
            block = self._build_symbol(symbol, ts, values, path, bounds)
            if block is None:
                self.symbols_without_windows.append(symbol)                    # Учет инструмента без пригодных обучающих примеров.
                continue

            self.blocks.append(block)                                          # Добавление только непустого блока инструмента.
            self.offsets.append(self.offsets[-1] + len(block.ends))            # Следующая глобальная граница = предыдущая + число окон инструмента.
            self.class_counts += np.bincount(block.targets, minlength=3)       # Суммирование частот классов по инструментам, minlength=3 сохраняет все классы.

        # Пустая выборка не может использоваться при обучении или оценке.
        if len(self) == 0:
            raise ValueError(f"No valid windows for split: {split}")

    # Формирование допустимых окон инструмента по времени свечей и меток E.
    def _build_symbol(self, symbol, ts, values, combined_file, bounds):
        start, end, label_start, label_end = bounds                            # Границы свечей и допустимого начала интервала меток в мс.
        w, H = self.window_size, self.label_horizon                            # Длина входа и интервала E.
        future = self.confirmation_offset                                      # Число свечей после входа до конца подтверждения метки.
        # Все исходные свечи должны относиться к текущему временному интервалу.
        if ts[0] < start or ts[-1] >= end:
            raise ValueError(f"Candles outside {self.split}: {symbol}")

        cuts = np.flatnonzero(np.diff(ts) != MINUTE_MS) + 1                    # Индексы после разрывов: разность соседних timestamp не равна 60000 мс.
        bounds_idx = np.r_[0, cuts, len(ts)]                                   # Границы непрерывных сегментов: начало, разрывы, исключающий конец.
        # Кандидаты: непрерывные w входных свечей и future свечей до подтверждения метки.
        candidates = [
            np.arange(a + w - 1, b - future, self.stride, dtype=np.int64)      # Индексы последней входной свечи, включая только полное подтверждение.
            for a, b in zip(bounds_idx[:-1], bounds_idx[1:])                   # a - начало сегмента, b - исключающая правая граница.
            if b - a >= w + future                                             # Минимальная длина сегмента: w + future свечей.
        ]
        if not candidates:
            return None
        ends = np.concatenate(candidates)                                      # Объединенный вектор индексов последних входных свечей.
        self.candidate_count += len(ends)                                      # Накопление числа окон без разрывов до отбора по меткам.

        label_ts = ts[ends] + self.label_offset * MINUTE_MS                    # Timestamp исходной строки y: конец входа + настроенное смещение.
        keep = (label_ts >= label_start) & (label_ts < label_end)              # Маска допустимых timestamp меток с учетом purge и embargo.
        ends, label_ts = ends[keep], label_ts[keep]                            # Согласованный отбор индексов окон и времени их меток.

        # Столбцы разметки для сопоставления, проверки задержки и определения класса.
        cols = ["symbol", "timestamp", "label", "variant", "is_labeled",
                "label_available_at", "available_after_bars"]
        # Таблица меток с логическим признаком is_labeled, допускающим пустые значения.
        labels = pd.read_csv(
            combined_file, usecols=cols,
            dtype={"symbol": str, "is_labeled": "boolean"}
        )

        # Файл должен содержать только метки E запрошенного инструмента.
        if not labels["symbol"].eq(symbol).all() or not labels["variant"].eq("E").all():
            raise ValueError(f"Wrong symbol or label variant: {combined_file}")
        lt = labels["timestamp"].to_numpy(dtype=np.int64)                      # Вектор timestamp начала интервалов разметки.
        # В расширенном файле каждой свече соответствует строка E,
        # в том числе is_labeled=False для отсутствующей разметки.
        if not np.array_equal(lt, ts):
            raise ValueError(f"Candle and label timestamps differ: {combined_file}")
        # Упорядоченность, уникальность и минутная сетка нужны для двоичного поиска.
        if np.any(np.diff(lt) <= 0) or np.any(lt % MINUTE_MS != 0):
            raise ValueError(f"Invalid label timestamps: {combined_file}")
        # Метки физически должны находиться внутри текущей выборки.
        if len(lt) and (lt[0] < start or lt[-1] >= end):
            raise ValueError(f"Labels outside {self.split}: {combined_file}")

        if len(lt) == 0 or len(ends) == 0:
            return None

        j = np.searchsorted(lt, label_ts)                                      # Позиции вставки label_ts в отсортированный вектор lt, поиск O(log N) на метку.
        found = j < len(lt)                                                    # Маска позиций, не вышедших за конец массива меток.
        ends, label_ts, j = ends[found], label_ts[found], j[found]             # Отбор согласованных кандидатов с существующей позицией в массиве меток.
        found = lt[j] == label_ts                                              # Маска точного совпадения timestamp, а не ближайшей метки.
        ends, j = ends[found], j[found]                                        # Индексы окон и соответствующих строк разметки после точного сопоставления.
        labeled = labels["is_labeled"].fillna(False).to_numpy(dtype=bool)      # Логический признак наличия метки, пустое значение считается False.
        ends, j = ends[labeled[j]], j[labeled[j]]                              # Отбор только строк с is_labeled == True.

        if len(ends) == 0:
            return None
        y = labels["label"].to_numpy(dtype=np.float64)[j]                      # Исходные значения целевых классов по найденным строкам.
        # Время, когда значение метки действительно известно, в мс.
        available = labels["label_available_at"].to_numpy(dtype=np.float64)[j]
        delay = labels["available_after_bars"].to_numpy(dtype=np.float64)[j]   # Число минут от начала интервала метки до ее доступности.

        expected_available = ts[ends] + (self.confirmation_offset + 1) * MINUTE_MS  # Номинальное закрытие последней свечи подтверждения.
        # Для E задержка от начала метки H + 1, а время доступности должно совпадать с расчетом.
        if np.any(delay != H + 1) or np.any(available != expected_available):
            raise ValueError(f"Label horizon or availability mismatch: {symbol}")
        # Проверка, что все найденные значения соответствуют допустимым классам.
        if not np.isin(y, self.class_values).all():
            raise ValueError(f"Unknown class values: {symbol}")

        keep = available <= end                                                # Маска меток, доступных к правой границе выборки, без выхода в будущее другой выборки.
        ends, y = ends[keep], y[keep]                                          # Отбор окон и целевых значений по моменту доступности метки.
        if len(ends) == 0:
            return None

        targets = np.searchsorted(self.class_values, y).astype(np.uint8)       # Преобразование классов -1, 0, 1 в индексы 0, 1, 2 с хранением в uint8.
        if self.normalizer.mode == "robust":
            # Robust-преобразование не зависит от положения свечи в окне.
            # Один массив в памяти вместо повторной нормализации каждой свечи.
            features = self.normalizer.transform_window(symbol, values)        # Матрица всех свечей: (x - медиана) / масштаб по train; расчет один раз.
        else:
            features = values                                                  # Исходная матрица для relative_robust, преобразование зависит от начала окна.

        # Блок инструмента; int32 для индексов окон уменьшает расход памяти.
        return SymbolWindows(symbol, ts, features, ends.astype(np.int32), targets)

    # Общее число допустимых окон для len(dataset) и DataLoader.
    def __len__(self):
        return self.offsets[-1]                                                # Последняя накопленная граница равна числу всех окон.

    # Преобразование глобального индекса Dataset в блок инструмента и локальный индекс.
    def _locate(self, index):
        if index < 0:
            index += len(self)                                                 # Отрицательный индекс отсчитывается от конца Dataset.
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect_right(self.offsets, index) - 1                              # Номер блока по накопленным границам, двоичный поиск.
        return self.blocks[i], index - self.offsets[i]                         # Блок и локальный индекс = глобальный индекс - начало блока.

    # Выдача одного окна и целевого класса по индексу для формирования батча DataLoader.
    def __getitem__(self, index):
        block, i = self._locate(index)                                         # Блок инструмента и локальный индекс окна.
        e = int(block.ends[i])                                                 # Индекс последней входной свечи.
        x = block.features[e - self.window_size + 1:e + 1]                     # Срез от e - window_size + 1 до e включительно, форма (время, признаки).
        if self.normalizer.mode != "robust":
            # Относительные признаки от начала окна и масштабирование по статистике train.
            x = self.normalizer.transform_window(
                block.symbol, x, int(block.timestamps[e])
            )
        return x.T, np.int64(block.targets[i])                                 # Транспонирование до (признаки, время) для Conv1d; целевой класс int64 для CrossEntropyLoss.

    # Служебные данные окна для проверки временного сопоставления, не вход CNN.
    def metadata(self, index):
        block, i = self._locate(index)                                         # Блок инструмента и локальный индекс окна.
        e = int(block.ends[i])                                                 # Индекс последней входной свечи.
        t = int(block.timestamps[e])                                           # t - время открытия последней входной свечи.
        target = t + self.forecast_horizon * MINUTE_MS                         # Открытие целевой свечи: t + forecast_horizon * 60000.
        label_ts = t + self.label_offset * MINUTE_MS                            # Время исходной строки с y.
        # Словарь временных границ окна, интервала метки и исходного класса.
        return {
            "symbol": block.symbol,
            "window_start": int(block.timestamps[e - self.window_size + 1]),   # Открытие первой входной свечи.
            "window_end": t,                                                   # Открытие последней входной свечи.
            "label_timestamp": label_ts,                                        # Timestamp исходной метки E.
            "target_timestamp": target,                                        # Открытие прогнозируемой свечи.
            "label_available_at": label_ts + (self.label_horizon + 1) * MINUTE_MS, # Закрытие последней свечи интервала E.
            "label": int(self.class_values[block.targets[i]]),                 # Восстановление исходного класса -1, 0 или 1 по его индексу.
        }


# Проверочный запуск Dataset из командной строки: train, val, статистика и первое окно.
def main():
    parser = argparse.ArgumentParser()                                         # Парсер параметров запуска.
    # Путь к конфигурации CNN, по умолчанию configs/cnn_config.json.
    parser.add_argument("--config", default=str(ROOT / "configs/cnn_config.json"))
    parser.add_argument("--max-symbols", type=int, default=None)               # Ограничение числа инструментов для проверки, None - все инструменты.
    args = parser.parse_args()                                                 # Аргументы командной строки.
    config = load_config(args.config)                                          # Параметры CNN из указанного JSON.

    symbols = None                                                             # None означает отсутствие ограничения по инструментам.
    if args.max_symbols is not None:
        if args.max_symbols < 1:
            parser.error("--max-symbols must be positive")
        paths = combined_paths(config, "train")                                 # Файлы train в стабильном порядке
        symbols = {symbol_from_path(p) for p in paths[:args.max_symbols]}       # Коды первых max_symbols инструментов, одинаковый набор для train и val.

    normalizer = fit_train_normalizer(config, symbols)                         # Нормализатор, рассчитанный исключительно на train.
    print("Нормализация train:", len(normalizer.stats), "инструментов")
    print("Привязка метки:", config.get("label_alignment", "interval_end"))

    for split in ("train", "val"):                                             # Проверка train и val, test не используется при разработке модели.
        dataset = DatasetCNN(config, split, normalizer, symbols)               # Dataset текущей выборки с уже рассчитанным нормализатором.
        print(f"\n{split.upper()}")
        print("Инструменты с окнами:", len(dataset.blocks))
        print("Кандидаты до отбора по меткам:", dataset.candidate_count)
        print("Доступные окна:", len(dataset))
        # Распределение классов: исходная метка и число примеров.
        print("Классы:", dict(zip(config["class_values"], dataset.class_counts.tolist())))
        print("Новые инструменты без train-статистики:", dataset.skipped_new_symbols)
        print("Инструменты без доступных окон:", dataset.symbols_without_windows)
        x, y = dataset[0]                                                      # Первое входное окно и индекс его истинного класса.
        print("X:", x.shape, x.dtype, "| y:", y, y.dtype)
        # Печатная проверка времени окна и метки: перевод timestamp из мс в UTC ISO.
        print("Первое окно:", {
            k: pd.to_datetime(v, unit="ms", utc=True).isoformat()
            if k in ("window_start", "window_end", "label_timestamp",
                     "target_timestamp", "label_available_at") else v
            for k, v in dataset.metadata(0).items()
        })
        del dataset                                                            # Освобождение ссылки на Dataset перед построением следующей выборки.


# Запуск проверочной процедуры только при выполнении файла как программы.
if __name__ == "__main__":
    main()
