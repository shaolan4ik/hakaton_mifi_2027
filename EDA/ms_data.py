"""MarketScreener. Чтение поставки 2026-10-v1 для ноутбуков EDA, версия 8."""
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

NAME = "marketscreener-2026-10-v1.zip"
COLS = ["timestamp", "symbol", "rd_value", "open", "high", "low", "close", "volume"]
LIST = "manifests/2026-10-sha256sums.txt"
# Контрольные значения относятся к v1. Повторное сжатие ZIP на них не влияет.
LIST_SHA = "cc55d68a9f6b981c78f18f06fdd715ab297f69a70be42fd2be01fd007bf665d8"
INFO_SHA = "1485a827b056a9ba376550c8e2f58ecc4a8ee673e860f55d99bab685a92284d1"


def locate():
    """MS_DATA принимает папку с raw и manifests или ZIP. MS_ZIP оставлен для совместимости."""
    custom = os.getenv("MS_DATA") or os.getenv("MS_ZIP")
    if custom:
        p = Path(custom).expanduser()
        if p.exists():
            return p
        raise FileNotFoundError(p)
    for base in (Path.cwd(), Path.cwd().parent):
        for p in (base/NAME, base/Path(NAME).stem, base):
            if p.is_file() or (p/LIST).is_file():
                return p
    raise FileNotFoundError(f"Укажите путь к {NAME} или к распакованной папке через MS_DATA.")


@contextmanager
def source(path):
    """Возвращает чтение по относительному пути и имена имеющихся CSV без распаковки."""
    if path.is_dir():
        files = [p.relative_to(path).as_posix() for p in (path/"raw").rglob("*.csv")
                 if p.is_file() and not p.name.startswith("._")]
        yield lambda key: (path/key).read_bytes(), files
    else:
        with ZipFile(path) as z:
            names = [s for s in z.namelist() if not s.startswith("__MACOSX/")]
            roots = [s[:-len(LIST)] for s in names if s == LIST or s.endswith("/" + LIST)]
            if len(roots) != 1:
                raise ValueError("В ZIP требуется один файл SHA-256 за октябрь 2026.")
            root = roots[0]
            files = [s[len(root):] for s in names if s.startswith(root + "raw/")
                     and s.endswith(".csv") and not Path(s).name.startswith("._")]
            yield lambda key: z.read(root + key), files


def inventory(read, files):
    """Сверяем файл контрольных сумм и состав CSV, включая повторы имён в ZIP."""
    raw = read(LIST)
    if sha256(raw).hexdigest() != LIST_SHA:
        raise ValueError("Файл контрольных сумм не совпадает с поставкой 2026-10-v1.")
    hashes = {}
    for line in raw.decode().splitlines():
        digest, name = line.split(maxsplit=1)
        hashes[name] = digest
    if sorted(files) != sorted(hashes):
        raise ValueError("Состав CSV отличается от списка в архиве. Проверьте и повторы имён.")
    return hashes


def reference(read):
    raw = read("manifests/2026-10-verification.json")
    if sha256(raw).hexdigest() != INFO_SHA:
        raise ValueError("Контрольный отчёт отличается от оригинала.")
    info = json.loads(raw)
    manifest = read("manifests/2026-10-download-manifest.json")
    if sha256(manifest).hexdigest() != info["manifest_sha256"]:
        raise ValueError("Изменён манифест загрузки.")
    return info


def checked(read, name, hashes):
    data = read(name)
    if sha256(data).hexdigest() != hashes[name]:
        raise ValueError(f"Не совпадает SHA-256 файла {name}")
    return data


def iter_symbols(path):
    """В каждый момент читаем один символ. Сортируем даты, сохраняя порядок строк внутри CSV."""
    with source(path) as (read, files):
        hashes = inventory(read, files)
        groups = defaultdict(list)
        for name in sorted(files):
            groups[Path(name).stem].append(name)
        for symbol, names in sorted(groups.items()):
            # Все CSV v1 оканчиваются переводом строки. Оставляем только первый заголовок.
            raw = [checked(read, p, hashes) for p in names]
            block = raw[0] + b"".join(item.partition(b"\n")[2] for item in raw[1:])
            d = pd.read_csv(BytesIO(block), usecols=COLS, dtype={"symbol": "string"},
                            keep_default_na=False, float_precision="round_trip")
            if not d.pop("symbol").eq(symbol).all():
                raise ValueError(f"Неверный тикер в истории {symbol}")
            d.index = pd.to_datetime(d.pop("timestamp"), unit="ms", utc=True)
            if not d.index.is_monotonic_increasing or not d.index.is_unique:
                raise ValueError(f"Проверьте время в истории {symbol}")
            yield symbol, d



def read_checked(read, symbol, names, sha):
    """Проверки исходного формата поставки v1 перед анализом в 01."""
    raw, counts, dates = [], [], []
    size = 0
    for path in names:
        b = checked(read, path, sha)
        size += len(b)
        header, body = b.split(b'\n', 1)
        if not (header.decode().split(',') == COLS + ['signal_barrier']):
            raise ValueError(f"Заголовок CSV · {path}")
        if not (b.endswith(b'\n') and b'"' not in b and body):
            raise ValueError(f"Пустой файл или неверный формат CSV · {path}")
        if not (all(row.count(b',') == 8 for row in body.splitlines())):
            raise ValueError(f"Число полей · {path}")
        raw.append(b if not raw else body)
        counts.append(body.count(b'\n'))
        dates.append(pd.Timestamp(Path(path).parent.name, tz='UTC'))

    block = b''.join(raw)
    # В числовом столбце запись 1e-7 уже неотличима от 0.0000001.
    strings = pd.read_csv(BytesIO(block), usecols=['rd_value', 'volume'],
                          dtype='string', keep_default_na=False)
    d = pd.read_csv(BytesIO(block), usecols=COLS, dtype={'symbol':'string'},
                    keep_default_na=False, na_values=[''], float_precision='round_trip')
    if not (len(d) == sum(counts) and d.timestamp.dtype == 'int64'):
        raise ValueError(f"Число строк или тип timestamp · {symbol}")
    if not (d.symbol.notna().all() and d.symbol.eq(symbol).all()):
        raise ValueError(f"Символ · {symbol}")
    if not ((d.timestamp % 60_000 == 0).all()):
        raise ValueError(f"Шаг времени · {symbol}")
    t = pd.DatetimeIndex(pd.to_datetime(d.timestamp, unit='ms', utc=True))
    if not (t.normalize().equals(pd.DatetimeIndex(dates).repeat(counts))):
        raise ValueError(f"Дата файла · {symbol}")
    d.attrs['rd_exponent'] = int(strings.rd_value.str.contains('[eE]').sum())
    d.attrs['volume_decimals'] = max(len(v.partition('.')[2]) for v in strings.volume)
    return d, t, dates, counts, size


def check_reference(totals, daily, info):
    """Сопоставляем расчёты из CSV с контрольным отчётом."""
    for field, value in totals.items():
        if value != info[field]:
            raise ValueError(f"Расхождение с отчётом в поле {field}")
    for date, row in daily.dropna().iterrows():
        ref = info['daily'][date.strftime('%Y-%m-%d')]
        if row.rows != ref['rows'] or row.symbols != ref['files']:
            raise ValueError(f"Расхождение с отчётом за {date.date()}")
