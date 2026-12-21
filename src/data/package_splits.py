# Создание отдельных ZIP-архивов физических выборок и проверка их содержимого по SHA256.
import hashlib
import json
import shutil

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]                                     # Корень репозитория: два уровня выше папки src/data.
CONFIG_PATH = ROOT / 'configs/split_config.json'                               # Конфигурация разделения

with CONFIG_PATH.open(encoding='utf-8') as file:
    config = json.load(file)                                                   # Параметры разделения, версии данных и пути.

OUTPUT_DIR = (ROOT / config['output_dir']).resolve()                           # Абсолютный путь к разделенным CSV.
VERIFY_PATH = OUTPUT_DIR.parent / 'split-verification.json'                    # Путь к отчету независимой проверки разделения.
VERSION = config['split_version']                                              # Версия разделения
ARCHIVE_DIR = OUTPUT_DIR.parent / 'archives' / f'split-{VERSION}'              # Папка комплекта для передачи разделенных данных коллегам.


# Расчет SHA256 по содержимому файла для проверки неизменности.
def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()                 # Хеш байтов исходного файла в шестнадцатеричной форме.


# Сохранение объекта data в JSON по указанному пути в UTF-8.
def save_json(path, data):
    with path.open('w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=4)                    # JSON с сохранением русских символов и отступом 4 пробела.


# Проверка разделения по отчету, упаковка CSV по выборкам и создание комплекта с манифестом.
def main():
    with VERIFY_PATH.open(encoding='utf-8') as file:
        report = json.load(file)                                               # Результаты независимой проверки

    # Сверка версии датасета, версии разделения и границ выборок с текущей конфигурацией.
    for key in ('dataset_version', 'split_version', 'splits'):
        if report[key] != config[key]:                                         # Совпадение отчета с конфигурацией
            raise ValueError(f'Несовпадение параметра: {key}')

    # Архивировать разрешено только успешно проверенные результаты.
    if report['status'] != 'verified':
        raise ValueError('Разделение не прошло проверку')

    expected = {item['path']: item for item in report['files']}                # Словарь ожидаемый относительный путь CSV -> статистика и SHA256.
    # Фактическое множество относительных путей CSV в выходной папке.
    actual = {p.relative_to(OUTPUT_DIR).as_posix()
              for p in OUTPUT_DIR.rglob('*.csv')}                              # Фактический состав CSV

    # Состав CSV должен совпадать с отчетом, дубликаты записей недопустимы.
    if set(expected) != actual or len(expected) != len(report['files']):
        raise ValueError('Состав CSV не совпадает с отчетом')

    if ARCHIVE_DIR.exists():
        raise FileExistsError(ARCHIVE_DIR)                                     # Защита готового комплекта от перезаписи

    ARCHIVE_DIR.parent.mkdir(parents=True, exist_ok=True)                      # Создание родительской папки для архивов при ее отсутствии.

    # Временная рабочая папка с автоматической очисткой при исключении.
    with TemporaryDirectory(dir=ARCHIVE_DIR.parent) as temp:
        stage = Path(temp) / 'package'                                         # Путь к временному комплекту всех архивов и метаданных.
        stage.mkdir()
        checksums = {}                                                         # Словарь имя ZIP -> размер в байтах и SHA256.

        for split in config['splits']:
            # Отсортированные проверенные пути CSV текущей выборки.
            members = sorted(p for p in expected if p.startswith(split + '/'))
            if not members:
                raise ValueError(f'Пустая выборка: {split}')

            archive_path = stage / f'marketscreener_{split}_{VERSION}.zip'     # Путь к временному ZIP, имя содержит выборку и версию.

            # Создание ZIP со сжатием DEFLATE из проверенных файлов текущей выборки.
            with ZipFile(archive_path, 'w', ZIP_DEFLATED) as archive:
                for name in members:
                    archive.write(OUTPUT_DIR / name, arcname=name)             # Запись файла с относительным путем split/SYMBOL.csv внутри ZIP.

            # Повторное открытие архива для проверки состава и содержимого.
            with ZipFile(archive_path, 'r') as archive:
                # Имена файлов в ZIP должны точно совпадать с ожидаемым списком.
                if sorted(archive.namelist()) != members:
                    raise ValueError(f'Некорректный состав архива: {split}')

                for name in members:
                    with archive.open(name) as file:
                        # SHA256 распакованных байтов CSV, считанных непосредственно из архива.
                        digest = hashlib.file_digest(file, 'sha256').hexdigest()
                    if digest != expected[name]['sha256']:                     # Сравнение SHA256 содержимого архива с независимым отчетом.
                        raise ValueError(f'Контрольная сумма не совпадает: {name}')

            # Сохранение размера и SHA256 уже проверенного архива в словаре по его имени.
            checksums[archive_path.name] = {
                'size_bytes': archive_path.stat().st_size,                     # Размер ZIP в байтах.
                'sha256': sha256(archive_path)                                 # SHA256 всего ZIP-файла.
            }
            print(f'{split.upper()}: {len(members)} CSV, архив проверен')

        manifest = dict(report)                                                # Новый словарь манифеста на основе отчета проверки.
        # Фиксация правил формирования обучающих примеров отдельно от физического разделения.
        manifest['sample_policy'] = {
            'window_size': config['window_size'],                              # Длина входного окна в свечах.
            'label_horizon': config['label_horizon'],                          # Горизонт вычисления метки в свечах.
            'minute_ms': config['minute_ms'],                                  # Шаг минутных данных в мс.
            'purge_bars': config['purge_bars'],                                # Число баров purge перед границей.
            'embargo_bars': config['embargo_bars'],                            # Число баров embargo после границы.
            'purge_embargo_applied_to_raw': False,                             # Физические CSV не урезаны по purge и embargo.
            'labels_included': False,                                          # Архивы содержат свечи без файлов меток.
            'sample_eligibility_verified': False                               # Пригодность обучающих окон здесь не проверяется.
        }
        manifest['archives'] = checksums                                       # Размеры и SHA256 всех готовых архивов в манифесте.
        save_json(stage / 'split-manifest.json', manifest)                     # Запись общего манифеста.
        shutil.copyfile(CONFIG_PATH, stage / 'split_config.json')              # Копирование использованной конфигурации.
        # Копирование описания разделения для команды.
        shutil.copyfile(ROOT / 'reports/data-audit.md', stage / 'data-audit.md')
        stage.rename(ARCHIVE_DIR)                                              # Перенос комплекта после успешной проверки

    print(f'Комплект для команды: {ARCHIVE_DIR}')


# Запуск упаковки только при выполнении файла как программы.
if __name__ == '__main__':
    main()
