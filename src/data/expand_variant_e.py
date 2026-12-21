# Расширение разметки E с сохранением всех исходных свечей и существующих меток.
import argparse
import csv
import gzip
import hashlib
import json
import shutil
from datetime import datetime, timezone
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]                                      # Корень репозитория
SPLITS = ("train", "val", "test")                                               # Независимые временные выборки
RAW_COLUMNS = [                                                                 # Исходный порядок свечей
    "timestamp", "symbol", "rd_value", "open", "high", "low",
    "close", "volume", "signal_barrier"
]
LABEL_COLUMNS = [                                                               # Исходный порядок разметки Variant E
    "symbol", "timestamp", "close", "label", "variant", "deadband_pct",
    "r_fwd_pct", "path_agree", "mae_pct", "label_available_at",
    "available_after_bars", "is_labeled"
]
LABEL_ONLY = [name for name in LABEL_COLUMNS if name not in RAW_COLUMNS]        # Поля разметки без трех общих полей
OUTPUT_COLUMNS = RAW_COLUMNS + LABEL_ONLY                                       # 9 полей свечи + 9 полей разметки
METADATA = ("label-definition.json", "deadband-by-symbol.csv")                  # Неизменяемые определения разметки
MANIFEST_NAME = "label-split-manifest.json"                                     # Манифест разделенной разметки


# Чтение JSON с поддержкой BOM.
def read_json(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


# UTC timestamp начала даты в миллисекундах.
def date_ms(value):
    dt = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)                                           # Секунды * 1000


# Контрольная сумма файла для аудита происхождения.
def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# Список файлов разметки по символам внутри одной выборки.
def label_paths(directory):
    return {
        path.name[len("symbol="):-len(".csv.gz")]: path
        for path in sorted(directory.glob("symbol=*.csv.gz"))
    }


# Проверка заголовка CSV без изменения формата и состава источника.
def check_header(reader, expected, path):
    header = next(reader, None)                                                 # Первая строка CSV
    if header != expected:
        raise ValueError(f"Unexpected header: {path}: {header}")


# Чтение и проверка строк разметки в порядке timestamp.
def checked_labels(reader, symbol, bounds, minute_ms, path):
    start, end = bounds                                                         # Границы выборки [start, end)
    previous = None                                                             # Timestamp предыдущей метки
    for line, label in enumerate(reader, start=2):
        if len(label) != len(LABEL_COLUMNS):
            raise ValueError(f"Wrong row structure: {path}:{line}")
        ts = int(label[1])                                                      # Timestamp начала интервала E
        # Проверка ключей, минутной сетки и варианта метки.
        if (label[0] != symbol or label[4] != "E" or not start <= ts < end
                or ts % minute_ms != 0 or (previous is not None and ts <= previous)):
            raise ValueError(f"Invalid label key or variant: {path}:{line}")
        previous = ts
        yield ts, label


# Левое соединение: сохраняются все исходные свечи, даже если метка отсутствует.
# Объем памяти ограничен строками одного инструмента в одной выборке.
def merge_symbol(raw_path, label_path, destination, symbol, bounds, minute_ms):
    start, end = bounds                                                         # Календарные границы выборки [start, end)
    rows = []                                                                   # Результат текущего инструмента
    previous = None                                                             # Timestamp предыдущей свечи
    matched = 0                                                                 # Число найденных исходных строк E
    missing = 0                                                                 # Число свечей без исходной строки E
    label_indices = [LABEL_COLUMNS.index(name) for name in LABEL_ONLY]          # Позиции сохраняемых полей E

    # Для отсутствующей строки E класс и все расчетные поля остаются пустыми.
    # variant обозначает схему данных; is_labeled=False запрещает обучение на этой метке.
    missing_fields = {"variant": "E", "is_labeled": "False"}
    unlabeled = [missing_fields.get(name, "") for name in LABEL_ONLY]           # Поля новой неразмеченной строки

    with (raw_path.open(encoding="utf-8-sig", newline="") as raw_file,
          gzip.open(label_path, "rt", encoding="utf-8-sig", newline="") as label_file):
        raw_reader = csv.reader(raw_file, strict=True)                          # Исходные значения без преобразования
        label_reader = csv.reader(label_file, strict=True)                      # Метки без пересчета
        check_header(raw_reader, RAW_COLUMNS, raw_path)
        check_header(label_reader, LABEL_COLUMNS, label_path)

        # Два отсортированных потока: по свечам идем последовательно,
        # по разметке переходим вперед только после точного совпадения ключа.
        labels = checked_labels(label_reader, symbol, bounds, minute_ms, label_path)
        current = next(labels, None)                                            # Текущая пара (timestamp, строка E)
        for line, raw in enumerate(raw_reader, start=2):
            place = f"{symbol}, line {line}, {raw_path.parent.name}"            # Место потенциального расхождения
            if len(raw) != len(RAW_COLUMNS) or raw[1] != symbol:
                raise ValueError(f"Wrong raw row structure or symbol: {place}")

            raw_ts = int(raw[0])                                                # Timestamp свечи, мс
            # Уникальные возрастающие ключи внутри исходного сплита.
            if (not start <= raw_ts < end or raw_ts % minute_ms != 0 or
                    (previous is not None and raw_ts <= previous)):
                raise ValueError(f"Invalid timestamp: {place}: {raw_ts}")
            previous = raw_ts

            # Метка с timestamp меньше текущей свечи осталась без пары.
            # Это ошибка источника: ни одна существующая строка E не теряется.
            if current is not None and current[0] < raw_ts:
                raise ValueError(f"Label without source candle: {place}, timestamp={current[0]}")

            # Все 9 исходных полей копируются как строки; signal_barrier
            # не участвует в условиях, расчетах признаков или отборе.
            if current is None or current[0] > raw_ts:
                rows.append(raw + unlabeled)                                    # Свеча без метки, is_labeled=False
                missing += 1
                continue

            # Точный ключ (symbol, timestamp) найден.
            label_ts, label = current                                           # Timestamp и исходная строка E
            raw_close = Decimal(raw[6])                                         # Close исходной свечи
            label_close = Decimal(label[2])                                     # Close строки разметки

            # Точное числовое сравнение без округления:
            # разные записи одного числа допустимы (0.1 и 0.100).
            if (not raw_close.is_finite() or not label_close.is_finite() or
                    raw_close != label_close):
                raise ValueError(
                    f"Close mismatch: {place}, timestamp={label_ts}: "
                    f"raw={raw[6]}, label={label[2]}"
                )

            # Close берется из исходных свечей, все поля E копируются без изменений.
            rows.append(raw + [label[i] for i in label_indices])
            matched += 1
            current = next(labels, None)                                        # Переход к следующей строке E

        if current is not None:
            raise ValueError(f"Label without source candle: {label_path}, timestamp={current[0]}")

    if not rows:
        raise ValueError(f"Empty source candle file: {raw_path}")
    if len(rows) != matched + missing:
        raise ValueError(f"Row count mismatch: {raw_path}")

    # Сжатый CSV сохраняет исходный формат файлов разметки.
    with gzip.open(destination, "wt", encoding="utf-8", newline="", compresslevel=6) as file:
        writer = csv.writer(file, lineterminator="\n")                          # Единый формат строк LF
        writer.writerow(OUTPUT_COLUMNS)
        writer.writerows(rows)

    # Аудит происхождения: сравнение всех записанных полей с ожидаемыми.
    # Это проверка точности копирования, а не фильтрация по значениям полей.
    with gzip.open(destination, "rt", encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)                                  # Строки записанного результата
        check_header(reader, OUTPUT_COLUMNS, destination)
        for line, (actual, expected) in enumerate(zip_longest(reader, rows), start=2):
            if actual != expected:
                raise ValueError(f"Output differs from source: {destination}:{line}")

    return len(rows), matched, missing                                          # Все свечи, исходные метки, новые строки без метки


# Проверка источников и создание нового расширенного набора.
def expand(root, output, labels_dir=None, raw_dir=None):
    config = read_json(root / "configs/split_config.json")                      # Уже утвержденное разделение
    raw_dir = (root / (config["output_dir"] if raw_dir is None else raw_dir)).resolve()                           # Исходные разделенные свечи
    labels_dir = root / "data/processed/labels" if labels_dir is None else root / labels_dir
    minute_ms = int(config["minute_ms"])
    if minute_ms != 60_000:
        raise ValueError("Expected one-minute candles")

    # Защита исходников и уже созданного результата от перезаписи.
    output = output.resolve()
    labels_dir = labels_dir.resolve()
    if output == labels_dir or output.is_relative_to(labels_dir):
        raise ValueError("Output must be outside the original variant_e directory")
    if output == raw_dir or output.is_relative_to(raw_dir):
        raise ValueError("Output must be outside the source candles directory")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    source_manifest_path = labels_dir / MANIFEST_NAME                           # Манифест старых gzip-файлов
    source_manifest = read_json(source_manifest_path)
    if source_manifest["variant"] != "E" or source_manifest["splits"] != config["splits"]:
        raise ValueError("Variant E or split configuration mismatch")
    if source_manifest["split_version"] != config["split_version"]:
        raise ValueError("Split version mismatch")
    for name in METADATA:
        # Проверка неизменности определений меток.
        if sha256(labels_dir / name) != source_manifest["metadata_sha256"][name]:
            raise ValueError(f"Metadata checksum mismatch: {name}")

    old_records = {record["path"]: record for record in source_manifest["files"]}# Путь -> исходные строки и SHA256
    if len(old_records) != len(source_manifest["files"]):
        raise ValueError("Duplicate paths in source label manifest")

    # Состав пар файлов сверяется до начала записи.
    pairs = {}                                                                  # Выборка -> словари свечей и меток
    expected_paths = set()                                                      # Все пути файлов E в манифесте
    for split in SPLITS:
        raw_files = {path.stem: path for path in (raw_dir / split).glob("*.csv")}
        label_files = label_paths(labels_dir / split)
        if not raw_files or raw_files.keys() != label_files.keys():
            raise ValueError(
                f"Different symbol sets in {split}: "
                f"raw only={sorted(raw_files.keys() - label_files.keys())}; "
                f"labels only={sorted(label_files.keys() - raw_files.keys())}"
            )
        pairs[split] = (raw_files, label_files)
        expected_paths.update(f"{split}/{path.name}" for path in label_files.values())
    if expected_paths != set(old_records):
        raise ValueError("Source label files do not match the label manifest")

    bounds = {                                                                  # Календарные границы в мс
        name: (date_ms(period["start"]), date_ms(period["end"]))
        for name, period in config["splits"].items()
    }
    summary = {split: {"files": 0, "rows": 0} for split in SPLITS}              # Счетчики проверенных файлов и строк
    source_summary = {split: {"files": 0, "rows": 0} for split in SPLITS}       # Исходные строки разметки E
    added = {split: 0 for split in SPLITS}                                      # Добавленные строки без меток
    records = []                                                                # Новый манифест выходных файлов
    total_files = len(expected_paths)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Полная запись и проверка во временной папке на том же диске.
    # При любой ошибке временные файлы удаляются, исходные данные не меняются.
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "expanded"                                         # Временный каталог результата
        stage.mkdir()
        for name in METADATA:
            shutil.copyfile(labels_dir / name, stage / name)                    # Определения меток без изменения

        for split, (raw_files, label_files) in pairs.items():
            (stage / split).mkdir()
            for symbol in sorted(raw_files):
                raw_path = raw_files[symbol]
                label_path = label_files[symbol]
                relative = f"{split}/{label_path.name}"                         # Путь файла внутри датасета
                previous_record = old_records[relative]                         # Исходная запись манифеста

                raw_hash = sha256(raw_path)                                     # Контрольная сумма исходных свечей
                label_hash = sha256(label_path)                                 # Контрольная сумма исходных меток
                if label_hash != previous_record["sha256"]:
                    raise ValueError(f"Source label checksum mismatch: {relative}")

                destination = stage / relative
                count, matched, missing = merge_symbol(
                    raw_path, label_path, destination, symbol, bounds[split], minute_ms
                )                                                               # Все свечи, исходные метки, новые строки
                if matched != previous_record["rows"]:
                    raise ValueError(f"Source manifest row count mismatch: {relative}")

                # Актуальная запись манифеста с происхождением обоих источников.
                records.append({
                    **previous_record,
                    "path": relative,
                    "rows": count,
                    "source_label_rows": matched,
                    "added_unlabeled_rows": missing,
                    "sha256": sha256(destination),
                    "source_raw_sha256": raw_hash,
                    "source_label_sha256": label_hash,
                })
                summary[split]["files"] += 1
                summary[split]["rows"] += count
                source_summary[split]["files"] += 1
                source_summary[split]["rows"] += matched
                added[split] += missing
                if len(records) % 25 == 0 or len(records) == total_files:
                    print(f"Проверено файлов: {len(records)}/{total_files}", flush=True)

            # Исходная разметка сохранена в полном объеме, все дополнительные строки без меток.
            if source_summary[split] != source_manifest["statistics"][split]:
                raise ValueError(f"Source label statistics mismatch: {split}")
            if summary[split]["rows"] != source_summary[split]["rows"] + added[split]:
                raise ValueError(f"Expanded row count mismatch: {split}")

        # input_rows в исходном манифесте относится к исходной разметке, а не к свечам.
        if sum(item["rows"] for item in source_summary.values()) != source_manifest["input_rows"]:
            raise ValueError("Total source label row count mismatch")

        # Правила разметки и разделения не меняются. Обновляется статистика
        # выходных файлов, а исходная статистика разметки сохраняется отдельно.
        manifest = {
            **source_manifest,
            "files": records,
            "columns": OUTPUT_COLUMNS,
            "statistics": summary,
            "output_rows": sum(item["rows"] for item in summary.values()),
            "enrichment": {
                "version": "v2",
                "join_type": "left_raw_candles",
                "join_keys": ["symbol", "timestamp"],
                "join_scope": "within_split_and_symbol",
                "source_manifest_sha256": sha256(source_manifest_path),
                "source_label_statistics": source_summary,
                "added_unlabeled_rows": added,
                "total_added_unlabeled_rows": sum(added.values()),
                "row_count_changed_vs_source_labels": any(added.values()),
                "source_candle_rows_preserved": True,
                "source_label_rows_preserved": True,
                "new_rows_policy": "variant=E, is_labeled=False, other label fields empty",
                "close_numeric_equality_verified_for_matched_rows": True,
                "signal_barrier": "provenance_audit_only_copied_without_filtering",
            },
        }
        with (stage / MANIFEST_NAME).open("w", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=4)

        # Публикация результата только после завершения всех проверок.
        stage.rename(output)

    print("\nРезультаты расширения:")
    for split, count in summary.items():
        print(f"{split.upper()}: {count['files']:,} файлов, {count['rows']:,} свечей, "
              f"{source_summary[split]['rows']:,} исходных строк E, {added[split]:,} добавлено без меток")
    print(f"Всего строк: {sum(item['rows'] for item in summary.values()):,}")
    print(f"Всего добавлено строк без меток: {sum(added.values()):,}")
    print(f"Колонок: {len(OUTPUT_COLUMNS)}")
    print("Close: числовые значения совпадают во всех сопоставленных строках")
    print(f"Результат: {output}")
    print("Расширение Variant E успешно завершено.")


# Запуск из корня репозитория. Исходные данные не перезаписываются.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/processed/ready")# Папка проверенного результата
    parser.add_argument("--labels-dir", default="data/processed/labels")        # Исходная разметка E до расширения
    parser.add_argument("--raw-dir", default=None)                               # Необязательный путь к архиву свечей
    args = parser.parse_args()
    expand(ROOT, ROOT / args.output_dir, args.labels_dir, args.raw_dir)


if __name__ == "__main__":
    main()
