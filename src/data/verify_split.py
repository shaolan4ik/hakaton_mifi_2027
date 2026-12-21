# Независимая проверка физического разделения: все исходные строки, порядок, пропуски и контрольные суммы.
import csv
import hashlib
import json

from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]                                     # Корень репозитория: два уровня выше папки src/data.

with open(ROOT / "configs/split_config.json", encoding="utf-8") as file:
    config = json.load(file)                                                   # Общая конфигурация путей и календарных границ выборок.

SOURCE_DIR = (ROOT / config["source_dir"]).resolve()                           # Исходные данные
OUTPUT_DIR = (ROOT / config["output_dir"]).resolve()                           # Разделенные данные
REPORT_PATH = OUTPUT_DIR.parent / "split-verification.json"                    # Локальный отчет
MINUTE_MS = config["minute_ms"]                                                # Длительность минуты в мс

# Ожидаемый состав и порядок столбцов исходного и объединенного CSV.
COLUMNS = ["timestamp", "symbol", "rd_value", "open", "high", "low",
           "close", "volume", "signal_barrier"]                                # Ожидаемые столбцы CSV


# Преобразование даты YYYY-MM-DD в время начала суток UTC в мс.
def date_to_ms(value):
    """Начало суток UTC в миллисекундах."""
    dt = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)     # Дата из строки с явно заданным часовым поясом UTC.
    return int(dt.timestamp() * 1000)                                          # Unix timestamp: секунды * 1000


# Словарь (начало, исключающий конец) в мс для каждой выборки.
BOUNDS = {
    name: (date_to_ms(b["start"]), date_to_ms(b["end"]))
    for name, b in config["splits"].items()
}                                                                              # Границы выборок в миллисекундах


# Определение единственной выборки по Unix timestamp открытия свечи.
def get_split(timestamp):
    """Выборка по временной метке свечи."""
    # Выборки, содержащие timestamp в полуинтервале [start, end).
    matches = [name for name, (start, end) in BOUNDS.items()
               if start <= timestamp < end]                                    # Полуинтервал [start, end)
    # Отсутствие или пересечение интервалов означает ошибку конфигурации.
    if len(matches) != 1:
        raise ValueError(f"Неоднозначная выборка: {timestamp}")
    return matches[0]


# Расчет SHA256 по содержимому файла для проверки неизменности данных.
def sha256(path):
    """Контрольная сумма файла SHA256."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()                 # Хеш содержимого файла


# Открытие CSV через ExitStack и проверка состава и порядка столбцов.
def open_csv(stack, path):
    """Чтение CSV с проверкой заголовка."""
    file = stack.enter_context(path.open(encoding="utf-8-sig", newline=""))    # Файловый объект, закрываемый ExitStack при завершении или ошибке.
    reader = csv.reader(file, strict=True)                                     # Чтение полей без числовых преобразований
    if next(reader, None) != COLUMNS:
        raise ValueError(f"Некорректный заголовок: {path}")
    return reader


# Построчное сравнение исходных и объединенных свечей инструмента, расчет статистики по выборкам.
def verify_symbol(symbol, paths):
    """Сравнение всех исходных и объединенных строк инструмента."""
    readers = {}                                                               # Словарь split -> открытый CSV-итератор выходного файла.
    results = {}                                                               # Словарь split -> статистика проверенного выходного файла.
    previous = None                                                            # Timestamp предыдущей исходной свечи с учетом перехода между суточными файлами.

    with ExitStack() as stack:                                                 # Автоматическое закрытие выходных CSV
        # Суточные файлы инструмента в порядке дат.
        for path in sorted(paths):
            day_start = date_to_ms(path.parent.name)                           # Начало суток UTC в мс из названия папки.
            file_split = None                                                  # Выборка текущего суточного файла, определяется по первой строке.

            with ExitStack() as source_stack:
                source = open_csv(source_stack, path)                          # Итератор исходных строк после проверки заголовка.

                # Номер строки начинается с 2, поскольку первая строка содержит заголовок.
                for line, row in enumerate(source, start=2):
                    # Проверка количества полей и соответствия кода инструмента.
                    if len(row) != len(COLUMNS) or row[1] != symbol:
                        raise ValueError(f"Некорректная строка: {path}:{line}")

                    timestamp = int(row[0])                                    # Временная метка свечи
                    # Время свечи должно находиться в пределах суток: начало + 86400000 мс.
                    if not day_start <= timestamp < day_start + 86_400_000:
                        raise ValueError(f"Дата вне суток: {path}:{line}")
                    if timestamp % MINUTE_MS != 0:                             # Проверка минутной сетки
                        raise ValueError(f"Некорректная минута: {path}:{line}")
                    # Строго возрастающее время во всех суточных файлах исключает дубликаты.
                    if previous is not None and timestamp <= previous:
                        raise ValueError(f"Нарушение порядка: {path}:{line}")
                    previous = timestamp                                       # Запоминание timestamp для проверки следующей свечи.

                    split = get_split(timestamp)                               # Выборка по timestamp строки
                    if file_split is None:
                        file_split = split
                    # Один суточный CSV не должен пересекать границу выборки.
                    elif file_split != split:
                        raise ValueError(f"Файл пересекает границу: {path}")

                    # Выходной CSV для каждой выборки открывается один раз при первой строке.
                    if split not in readers:
                        target = OUTPUT_DIR / split / f"{symbol}.csv"          # Путь к объединенному CSV текущего инструмента.
                        readers[split] = open_csv(stack, target)               # Выходной итератор, сохраняемый между суточными исходными файлами.
                        # Начальные показатели выходного файла, включая первую свечу и счетчики разрывов.
                        results[split] = {
                            "path": f"{split}/{symbol}.csv",
                            "source_files": 0,
                            "rows": 0,
                            "first_timestamp": timestamp,
                            "last_timestamp": None,
                            "gaps": 0,
                            "missing_minutes": 0
                        }

                    if next(readers[split], None) != row:                      # Точное построчное сравнение всех полей исходного и выходного CSV.
                        raise ValueError(f"Несовпадение: {path}:{line}, {split}")

                    stat = results[split]                                      # Текущая статистика выходного файла выбранной выборки.
                    last = stat["last_timestamp"]                              # Timestamp предыдущей свечи внутри этой выборки.
                    # Разрыв внутри выборки: текущая свеча отстоит от предыдущей более чем на минуту.
                    if last is not None and timestamp - last > MINUTE_MS:
                        stat["gaps"] += 1                                      # Число разрывов, независимо от длины каждого.
                        # Накопление пропущенных свечей: разность времени / минуту - 1.
                        stat["missing_minutes"] += (
                            (timestamp - last) // MINUTE_MS - 1                # Число отсутствующих минут между двумя существующими свечами.
                        )
                    stat["last_timestamp"] = timestamp                         # Последний проверенный timestamp внутри выборки.
                    stat["rows"] += 1                                          # Число успешно сопоставленных строк.

            # Файл без строк данных не позволяет определить выборку.
            if file_split is None:
                raise ValueError(f"Пустой исходный файл: {path}")
            results[file_split]["source_files"] += 1                           # Число обработанных суточных CSV для данной выборки.

        # После чтения всех исходных файлов выходные CSV должны закончиться.
        for split, reader in readers.items():
            if next(reader, None) is not None:                                 # Проверка отсутствия лишних строк
                raise ValueError(f"Лишние строки: {split}/{symbol}.csv")

    for stat in results.values():
        target = OUTPUT_DIR / stat["path"]                                     # Полный путь к проверенному объединенному CSV.
        stat["size_bytes"] = target.stat().st_size                             # Размер выходного CSV в байтах
        stat["sha256"] = sha256(target)                                        # Контрольная сумма выходного CSV

    return results                                                             # Статистика проверенных выходных файлов текущего инструмента.


# Полная сверка всех исходных файлов, проверка списка результатов и запись JSON-отчета.
def main():
    """Независимая проверка разделения и сохранение результатов."""
    groups = defaultdict(list)                                                 # Словарь инструмент -> список путей к суточным CSV.
    for path in sorted(SOURCE_DIR.rglob("*.csv")):
        # Ожидаемая структура исходных файлов: дата/инструмент.csv.
        if len(path.relative_to(SOURCE_DIR).parts) != 2:
            raise ValueError(f"Неожиданная структура пути: {path}")
        groups[path.stem].append(path)                                         # Добавление суточного файла в группу по коду инструмента.

    if not groups:
        raise FileNotFoundError("Исходные CSV не найдены")

    # Начальная структура отчета с версиями, границами выборок и статистикой файлов.
    report = {
        "dataset_version": config["dataset_version"],
        "split_version": config["split_version"],
        "status": "verified",
        "splits": config["splits"],
        "summary": {},
        "files": []
    }
    expected_files = set()                                                     # Множество относительных путей ко всем проверенным выходным файлам.

    # Независимая проверка каждого инструмента с накоплением отчетных записей.
    for number, (symbol, paths) in enumerate(sorted(groups.items()), start=1):
        for stat in verify_symbol(symbol, paths).values():
            expected_files.add(stat["path"])                                   # Добавление проверенного пути для последующего сравнения состава папок.
            report["files"].append(stat)                                       # Добавление статистики файла, включая его SHA256.

        # Вывод прогресса каждые 25 инструментов и после последнего.
        if number % 25 == 0 or number == len(groups):
            print(f"Проверено инструментов: {number}/{len(groups)}")

    # Фактические относительные пути всех CSV под выходной папкой.
    actual_files = {
        path.relative_to(OUTPUT_DIR).as_posix()
        for path in OUTPUT_DIR.rglob("*.csv")
    }                                                                          # Фактический состав выходных CSV

    # Сравнение состава файлов: отсутствующие и лишние CSV недопустимы.
    if actual_files != expected_files:
        raise ValueError(
            f"Лишние CSV: {sorted(actual_files - expected_files)}; "
            f"Отсутствующие CSV: {sorted(expected_files - actual_files)}"
        )

    for split in BOUNDS:
        # Список проверенных файлов, принадлежащих текущей выборке.
        files = [s for s in report["files"] if s["path"].startswith(split + "/")]
        # Суммарная статистика: число файлов и суммы строк, разрывов и пропущенных минут.
        totals = {
            "output_files": len(files),
            **{key: sum(s[key] for s in files)
               for key in ("source_files", "rows", "gaps", "missing_minutes")}
        }                                                                      # Итоговые показатели выборки
        report["summary"][split] = totals                                      # Запись итоговых показателей текущей выборки в отчет.
        print(f"\n{split.upper()}: {totals}")

    report["total_rows"] = sum(s["rows"] for s in report["files"])             # Общее число проверенных свечей во всех выборках.
    # Общее число проверенных суточных исходных CSV.
    report["total_source_files"] = sum(s["source_files"] for s in report["files"])
    report["total_output_files"] = len(report["files"])                        # Общее число объединенных CSV по инструментам и выборкам.
    report["total_symbols"] = len(groups)                                      # Число уникальных инструментов исходного набора.

    temp_path = REPORT_PATH.with_suffix(".json.tmp")                           # Временный файл отчета
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=4)                  # Сохранение полной статистики и контрольных сумм во временный JSON.
    temp_path.replace(REPORT_PATH)                                             # Замена отчета только после успешной проверки

    print(f"\nВсего свечей: {report['total_rows']}")
    print(f"Отчет: {REPORT_PATH}")
    print("Проверка успешно завершена.")


# Запуск проверки только при выполнении файла как программы.
if __name__ == "__main__":
    main()
