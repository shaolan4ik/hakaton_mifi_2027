# Физическое разделение исходной разметки E по тем же календарным границам, что и свечи.
import csv
import gzip
import hashlib
import json
import shutil

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]                                     # Корень репозитория: два уровня выше папки src/data.
SOURCE = ROOT / 'artifacts/research-labels'                            # Папка исходных gzip-файлов размеченных инструментов.
OUTPUT = ROOT / 'data/processed/labels'                                        # Папка результата с метками E по train, val и test.
METADATA = ('label-definition.json', 'deadband-by-symbol.csv')                 # Файлы определения метки и порогов нейтрального класса по инструментам.


# Преобразование календарной даты в время начала суток UTC в мс.
def date_ms(value):
    dt = datetime.strptime(value, '%Y-%m-%d').replace(tzinfo=timezone.utc)     # Дата из строки YYYY-MM-DD с часовым поясом UTC.
    return int(dt.timestamp() * 1000)                                          # Unix timestamp в мс = timestamp в секундах * 1000.


# Расчет SHA256 файла для манифеста и проверки неизменности.
def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()                 # SHA256 по исходным байтам файла в шестнадцатеричной форме.


# Разделение меток E по timestamp с проверкой исходных свечей, запись файлов и общего манифеста.
def main():
    with (ROOT / 'configs/split_config.json').open(encoding='utf-8') as file:
        config = json.load(file)                                               # Конфигурация общих календарных границ и выходной папки свечей.

    # Словарь выборка -> (начало, исключающий конец) в мс UTC.
    bounds = {name: (date_ms(b['start']), date_ms(b['end']))
              for name, b in config['splits'].items()}                         # Границы выборок UTC
    raw_dir = (ROOT / config['output_dir']).resolve()                          # Абсолютный путь к физически разделенным свечам.

    # Защита уже созданной разметки от перезаписи.
    if OUTPUT.exists():
        raise FileExistsError(f'Выходная папка уже существует: {OUTPUT}')

    sources = sorted(SOURCE.glob('symbol=*.csv.gz'))                           # Список сжатых CSV исходных меток в фиксированном порядке.
    if not sources:
        raise FileNotFoundError(SOURCE)

    # Проверка наличия обязательных метаданных разметки.
    for name in METADATA:
        if not (SOURCE / name).is_file():
            raise FileNotFoundError(SOURCE / name)

    with (SOURCE / METADATA[0]).open(encoding='utf-8-sig') as file:
        definition = json.load(file)                                           # Определение исходного варианта меток из JSON.

    # Проверка, что используется именно основная разметка E.
    if definition['variant'] != 'E':
        raise ValueError('Ожидалась разметка E')

    # Множество кодов инструментов, присутствующих в разделенных свечах всех выборок.
    raw_symbols = {p.stem for split in bounds
                   for p in (raw_dir / split).glob('*.csv')}
    label_symbols = {p.name[len('symbol='):-len('.csv.gz')] for p in sources}  # Коды инструментов из имен label-файлов без префикса symbol= и расширения.
    if raw_symbols != label_symbols:                                           # Полное совпадение множества инструментов в свечах и разметке.
        raise ValueError(f'Нет меток: {raw_symbols - label_symbols}; '
                         f'Лишние метки: {label_symbols - raw_symbols}')

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)                           # Создание родительской папки результата при ее отсутствии.
    counts = {name: Counter(files=0, rows=0) for name in bounds}               # Счетчики выходных файлов и строк по выборкам.
    records = []                                                               # Список записей манифеста по каждому выходному gzip-файлу.
    input_rows = 0                                                             # Общее количество обработанных исходных строк разметки.

    # Временная папка для записи всех файлов до успешной проверки.
    with TemporaryDirectory(dir=OUTPUT.parent) as temp:
        stage = Path(temp) / 'variant_e'                                       # Рабочий путь будущего результата.
        stage.mkdir()
        # Создание временных подкаталогов train, val и test.
        for split in bounds:
            (stage / split).mkdir()

        # Обработка каждого исходного gzip-файла одного инструмента с нумерацией для прогресса.
        for number, path in enumerate(sources, 1):
            symbol = path.name[len('symbol='):-len('.csv.gz')]                 # Код инструмента из имени исходного файла.
            groups = {name: [] for name in bounds}                             # Словарь выборка -> список строк меток текущего инструмента.
            raw_keys = {}                                                      # Словарь выборка -> множество timestamp соответствующих свечей.

            for split in bounds:
                raw_path = raw_dir / split / f'{symbol}.csv'                   # Путь к объединенным свечам инструмента в текущей выборке.
                raw_keys[split] = set()                                        # Пустое множество на случай отсутствия свечей инструмента в выборке.
                if raw_path.exists():
                    with raw_path.open(encoding='utf-8-sig', newline='') as f:
                        # Множество timestamp исходных свечей для проверки соответствия каждой метки.
                        raw_keys[split] = {int(row['timestamp'])
                                           for row in csv.DictReader(f)}

            # Построчное чтение сжатого CSV разметки без изменения значений полей.
            with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as f:
                reader = csv.reader(f)                                         # CSV-итератор исходных строк меток.
                header = next(reader)                                          # Полный заголовок с исходным порядком столбцов.
                # Индексы служебных столбцов по их именам для проверки строк.
                idx = {name: header.index(name) for name in
                       ('symbol', 'timestamp', 'variant', 'is_labeled')}
                previous = None                                                # Timestamp предыдущей строки разметки инструмента.

                for row in reader:
                    # Число полей каждой строки должно совпадать с заголовком.
                    if len(row) != len(header):
                        raise ValueError(f'Некорректная строка: {path}')
                    ts = int(row[idx['timestamp']])                            # Время открытия свечи начала интервала разметки, в мс.
                    # Проверка инструмента и варианта метки в каждой строке.
                    if row[idx['symbol']] != symbol or row[idx['variant']] != 'E':
                        raise ValueError(f'Некорректный символ или вариант: {path}')
                    # Минутная сетка и строго возрастающие timestamp исключают дубликаты и нарушение порядка.
                    if ts % config['minute_ms'] or (previous is not None and ts <= previous):
                        raise ValueError(f'Некорректный timestamp: {path}, {ts}')
                    previous = ts                                              # Запоминание timestamp для сравнения со следующей строкой.
                    # Определение выборки по началу интервала метки, не по моменту ее доступности.
                    matches = [name for name, (start, end) in bounds.items()
                               if start <= ts < end]                           # Выборка по timestamp метки
                    # Метка должна принадлежать ровно одной выборке и иметь свечу с тем же timestamp.
                    if len(matches) != 1 or ts not in raw_keys[matches[0]]:
                        raise ValueError(f'Нет соответствующей свечи: {path}, {ts}')
                    groups[matches[0]].append(row)                             # Сохранение исходной строки без отбора по purge, embargo или is_labeled.
                    input_rows += 1                                            # Накопление числа прочитанных и проверенных строк.

            # Запись отдельных gzip-файлов по выборкам только при наличии строк инструмента.
            for split, rows in groups.items():
                if not rows:
                    continue
                destination = stage / split / path.name                        # Путь к временному gzip-файлу меток инструмента в текущей выборке.
                with gzip.open(destination, 'wt', encoding='utf-8', newline='') as f:
                    writer = csv.writer(f, lineterminator='\n')                # CSV-запись внутри gzip с единым символом конца строки LF.
                    writer.writerow(header)                                    # Запись исходного заголовка.
                    writer.writerows(rows)                                     # Запись всех полей строк без изменения исходных значений.

                # Повторное чтение результата для точного сравнения заголовка и всех строк.
                with gzip.open(destination, 'rt', encoding='utf-8', newline='') as f:
                    reader = csv.reader(f)                                     # CSV-итератор записанного gzip-файла.
                    if next(reader) != header or list(reader) != rows:
                        raise ValueError(f'Несовпадение содержимого: {destination}')

                counts[split]['files'] += 1                                    # Число записанных gzip-файлов данной выборки.
                counts[split]['rows'] += len(rows)                             # Число сохраненных строк меток данной выборки.
                # Запись пути, количества строк и SHA256 выходного gzip в манифест.
                records.append({'path': destination.relative_to(stage).as_posix(),
                                'rows': len(rows), 'sha256': sha256(destination)})

            # Вывод прогресса каждые 25 инструментов и после последнего.
            if number % 25 == 0 or number == len(sources):
                print(f'Инструменты: {number}/{len(sources)}')

        # Сумма строк train, val и test должна совпадать с исходным числом строк меток.
        if sum(c['rows'] for c in counts.values()) != input_rows:
            raise ValueError('Количество строк не совпадает')

        for name in METADATA:
            shutil.copyfile(SOURCE / name, stage / name)                       # Копирование исходного определения меток и порогов без изменений.

        # Манифест физического разделения: границы, правила отбора, статистика и хеши файлов.
        manifest = {
            'variant': 'E',                                                    # Версия алгоритма разметки E.
            'split_version': config['split_version'],                          # Версия примененного календарного разделения.
            'splits': config['splits'],                                        # Календарные интервалы train, val и test.
            'split_key': 'timestamp',                                          # Временной ключ разделения - начало интервала метки.
            'purge_embargo_applied': False,                                    # Purge и embargo на этом этапе не применяются.
            'is_labeled_filter_applied': False,                                # Строки с is_labeled == False также сохранены.
            'sample_eligibility_verified': False,                              # Пригодность обучающих окон проверяется на этапе Dataset.
            'input_files': len(sources),                                       # Число исходных gzip-файлов.
            'input_rows': input_rows,                                          # Число строк исходной разметки.
            'statistics': counts,                                              # Счетчики файлов и строк по выборкам.
            # Контрольные суммы исходных метаданных после копирования.
            'metadata_sha256': {name: sha256(stage / name) for name in METADATA},
            'files': records                                                   # Записи манифеста по выходным gzip-файлам.
        }
        with (stage / 'label-split-manifest.json').open('w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=4)               # Сохранение манифеста в JSON с отступом 4 пробела.
        stage.rename(OUTPUT)                                                   # Сохранение только проверенного результата

    for split, count in counts.items():
        print(f'{split.upper()}: {dict(count)}')
    print(f'Всего строк: {input_rows}')
    print(f'Результат: {OUTPUT}')
    print('Разделение разметки успешно завершено.')


# Запуск разделения меток только при выполнении файла как программы.
if __name__ == '__main__':
    main()
