# Физическое разделение свечей по датам без изменения значений и отбора окон. Все столбцы сохраняются.
import csv
import json

from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]                                     # Корень репозитория: два уровня выше папки src/data.

with open(ROOT / "configs/split_config.json", encoding="utf-8") as file:
    config = json.load(file)                                                   # Конфигурация путей, границ выборок и параметров разделения.

SOURCE_DIR = (ROOT / config["source_dir"]).resolve()                           # Абсолютный путь к исходным данным
OUTPUT_DIR = (ROOT / config["output_dir"]).resolve()                           # Абсолютный путь к разделенным данным

COLUMNS = [                                                                    # Состав и порядок столбцов CSV
    "timestamp",
    "symbol",
    "rd_value",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "signal_barrier"
]


# Преобразование календарной даты YYYY-MM-DD в начало суток UTC в миллисекундах.
def date_to_ms(value):
    """Преобразование даты UTC в Unix timestamp в миллисекундах."""

    dt = datetime.strptime(value, "%Y-%m-%d")                                  # Дата из строки заданного формата
    dt = dt.replace(tzinfo=timezone.utc)                                       # Установка часового пояса UTC

    return int(dt.timestamp() * 1000)                                          # Unix timestamp: секунды * 1000


# Определение единственной выборки по дате из имени папки исходных данных.
def get_split(day):
    """Определение выборки по дате исходного файла."""

    matches = [                                                                # Выборки, границы дат которых содержат заданный день.
        name
        for name, bounds in config["splits"].items()
        if bounds["start"] <= day < bounds["end"]                              # Дата в полуинтервале [start, end)
    ]

    if len(matches) != 1:                                                      # Проверка однозначности разделения
        raise ValueError(f"Неоднозначное разбиение для даты {day}")

    return matches[0]                                                          # Название единственной подходящей выборки.


# Индекс исходных CSV по паре (выборка, инструмент) для последующего объединения.
def collect_files():
    """Группировка исходных файлов по выборкам и инструментам."""

    groups = defaultdict(list)                                                 # Словарь (split, symbol) -> список путей к суточным CSV.
    files = sorted(SOURCE_DIR.rglob("*.csv"))                                  # Отсортированный список всех исходных CSV.

    if not files:
        raise FileNotFoundError("Исходные CSV не найдены")

    for path in files:

        parts = path.relative_to(SOURCE_DIR).parts                             # Части пути относительно исходной папки: дата и имя файла.

        if len(parts) != 2:                                                    # Проверка структуры YYYY-MM-DD/SYMBOL.csv
            raise ValueError(f"Неожиданная структура пути: {path}")

        day = parts[0]                                                         # Дата из названия папки
        symbol = path.stem                                                     # Код инструмента

        date_to_ms(day)                                                        # Проверка формата даты
        split = get_split(day)                                                 # Название выборки

        groups[(split, symbol)].append(path)                                   # Добавление файла в группу (выборка, инструмент)

    return groups, len(files)                                                  # Группы файлов и количество исходных CSV


# Объединение суточных CSV инструмента в один файл выборки, с проверкой порядка и состава строк.
def merge_files(paths, output_path, symbol):
    """Объединение суточных CSV одного инструмента."""

    rows = 0                                                                   # Число свечей, записанных в выходной файл.
    previous_timestamp = None                                                  # Время предыдущей свечи, включая границу между соседними файлами.

    with open(output_path, "w", encoding="utf-8", newline="") as out:

        writer = csv.writer(out, lineterminator="\n")                          # CSV-запись с единым символом конца строки LF.
        writer.writerow(COLUMNS)                                               # Запись заголовка

        for path in sorted(paths):                                             # Обработка файлов по возрастанию дат

            day_start = date_to_ms(path.parent.name)                           # Начало суток в мс
            day_end = day_start + 86_400_000                                   # Конец суток: начало + 24 * 60 * 60 * 1000

            with open(path, encoding="utf-8-sig", newline="") as source:

                reader = csv.reader(source)                                    # Построчное чтение CSV без преобразования числовых полей.
                header = next(reader)                                          # Заголовок исходного файла

                if header != COLUMNS:                                          # Проверка состава и порядка столбцов
                    raise ValueError(f"Некорректные столбцы: {path}")

                # Обработка свечей по порядку исходного файла.
                for row in reader:

                    if len(row) != len(COLUMNS):                               # Проверка количества полей
                        raise ValueError(f"Некорректная строка: {path}")

                    timestamp = int(row[0])                                    # Unix timestamp открытия свечи в миллисекундах.

                    if row[1] != symbol:                                       # Проверка соответствия коду инструмента
                        raise ValueError(f"Несовпадение symbol: {path}")

                    if not day_start <= timestamp < day_end:                   # Проверка принадлежности свечи указанным суткам
                        raise ValueError(f"Некорректная дата строки: {path}")

                    if previous_timestamp is not None:
                        if timestamp <= previous_timestamp:                    # Проверка порядка времени и отсутствия дубликатов
                            raise ValueError(
                                f"Нарушение порядка timestamp: {path}"
                            )

                    writer.writerow(row)                                       # Запись строки без изменения значений

                    previous_timestamp = timestamp                             # Временная метка для следующей проверки
                    rows += 1                                                  # Увеличение счетчика записанных свечей.

    return rows                                                                # Количество свечей после объединения.


# Основная процедура разделения: группировка файлов, объединение во временной папке и публикация результата.
def main():
    """Разделение исходного датасета и объединение файлов по инструментам."""

    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(SOURCE_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)                              # Создание выходной папки при ее отсутствии

    # Проверка, что существующие папки выборок не содержат данных.
    for split in config["splits"]:

        directory = OUTPUT_DIR / split                                         # Путь к папке выборки

        if directory.exists() and any(directory.iterdir()):                    # Защита готовых данных от перезаписи
            raise FileExistsError(
                f"Выходная папка не пуста: {directory}"
            )

    groups, source_count = collect_files()                                     # Группы файлов по выборке и инструменту, общее число исходных CSV.

    print(f"Исходных CSV: {source_count}")
    print(f"Выходных CSV: {len(groups)}")
    print()

    statistics = {                                                             # Счетчики исходных файлов, объединенных файлов и свечей по выборкам.
        split: {
            "source_files": 0,
            "output_files": 0,
            "rows": 0
        }
        for split in config["splits"]
    }

    with TemporaryDirectory(dir=OUTPUT_DIR) as temp:                           # Рабочая папка, удаляемая после завершения или ошибки.

        temp_dir = Path(temp)                                                  # Путь к временной папке в формате Path.

        for split in config["splits"]:
            (temp_dir / split).mkdir()                                         # Создание временных папок train, val и test

        # Последовательная обработка всех групп (выборка, инструмент).
        for number, ((split, symbol), paths) in enumerate(
            sorted(groups.items()), start=1                                    # Нумерация отсортированных групп с 1
        ):

            output_path = temp_dir / split / f"{symbol}.csv"                   # Путь к итоговому CSV инструмента

            rows = merge_files(paths, output_path, symbol)                     # Число свечей, записанных в объединенный CSV инструмента.

            statistics[split]["source_files"] += len(paths)                    # Количество обработанных исходных файлов
            statistics[split]["output_files"] += 1                             # Количество объединенных файлов
            statistics[split]["rows"] += rows                                  # Количество свечей в выборке

            if number % 25 == 0 or number == len(groups):                      # Вывод прогресса каждые 25 групп и в конце
                print(
                    f"Обработано инструментов по выборкам: "
                    f"{number}/{len(groups)}"
                )

        # Перенос всех сформированных выборок только после успешного объединения файлов.
        for split in config["splits"]:

            destination = OUTPUT_DIR / split                                   # Путь к постоянной папке выборки

            if destination.exists():
                destination.rmdir()                                            # Удаление пустой папки перед переносом

            (temp_dir / split).rename(destination)                             # Перенос готовой выборки на постоянное место

    print("\nРезультаты разделения:")

    # Статистика файлов, инструментов и свечей по каждой выборке.
    for split, values in statistics.items():

        print(f"\n{split.upper()}")
        print(f"  Исходных файлов: {values['source_files']:,}")
        print(f"  Инструментов:    {values['output_files']:,}")
        print(f"  Свечей:         {values['rows']:,}")

    # Общее число свечей = сумма числа строк train, val и test.
    total_rows = sum(
        values["rows"] for values in statistics.values()                       # Суммарное количество свечей всех выборок
    )

    print("\nВсего свечей:", total_rows)
    print("\nРазделение завершено.")


if __name__ == "__main__":                                                     # Запуск main только при выполнении файла как программы.
    main()