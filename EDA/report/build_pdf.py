"""Справка по данным MarketScreener, версия 8. Запуск после ноутбуков 01, 02, 03 и 04.

Числа в тексте сверяются с таблицами из tables/ и сохранёнными выводами ноутбуков.
Страница собирается в report/brief.html, PDF печатает Chrome, Edge или Chromium."""
from io import BytesIO
from pathlib import Path
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

root = Path(__file__).resolve().parents[1]
here = Path(__file__).resolve().parent
pdfpath = root / 'MarketScreener_brief.pdf'
htmlpath = here / 'brief.html'
VERSION, DATE, PAGES = 8, '15 декабря 2026', 7


def table(name, index=None):
    return pd.read_csv(root / 'tables' / f'{name}.csv', index_col=index)


def check(condition, label):
    if not condition:
        raise ValueError(f'Изменились данные ({label}). Пересмотрите текст справки.')


def saved_output(notebook, marker):
    """Сохранённый текстовый вывод ячейки ноутбука, в котором есть marker."""
    cells = json.loads((root / notebook).read_text(encoding='utf-8'))['cells']
    for cell in cells:
        for out in cell.get('outputs', []):
            text = ''.join(out.get('text', '')) or ''.join(out.get('data', {}).get('text/plain', ''))
            if marker in text:
                return text
    raise ValueError(f'Выполните {notebook} и сохраните вывод со строкой «{marker}».')


# ---------------------------------------------------------------- числа из таблиц
# Числа, вписанные в текст словами, привязаны к расчётам ноутбуков. Рисунки строятся по таблицам.
calendar = table('calendar', 'date')
files = table('files')
symbols = table('symbols', 'symbol')
gaps = table('gaps')
windows = table('change_windows', 'minutes')
rates = table('extreme_rates', 'group')
top20 = table('simultaneous_top20', 'utc')
activity = table('clock_activity').query('weekend == False').set_index('minute_utc')
coverage = table('coverage', 'window')
rd = table('rd_candles')

dates = sorted(calendar.index[calendar.symbols.notna()])
check(len(calendar) == 31 and len(dates) == 26, 'даты')
check(calendar.rows.sum() == 8184077 and len(files) == 5698 and len(symbols) == 243, 'объём архива')
check(calendar.rows.sum() / len(dates) > 300000, 'строк в сутки')
check(calendar.symbols[['2026-10-01', '2026-10-27']].tolist() == [191, 238], 'состав по датам')
span = files.assign(day=files.date.str[:10]).groupby('symbol').day.agg(['min', 'max', 'nunique'])
inside = span.apply(lambda s: sum(s['min'] <= d <= s['max'] for d in dates), axis=1)
check(span['nunique'].eq(26).sum() == 183 and inside.gt(span['nunique']).sum() == 3, 'история по датам')
check(symbols.first_after_oct01.sum() == 52 and symbols.ended_before_oct27.sum() == 5, 'границы историй')

pairs = windows.loc[1, 'exact']
check(len(gaps) == 1847 and pairs == 8181987, 'соседние минуты')
check(gaps.loc[gaps.symbol.eq('Q'), 'minutes'].max() == 9136, 'разрыв у Q')
long_gaps = gaps.minutes[gaps.minutes.gt(1440)] / 1440
check(len(long_gaps) == 3 and 1.5 < long_gaps.min() < 2.5 and 6 < long_gaps.max() < 7, 'разрывы в несколько суток')
check(len(table('segments')) == 2090, 'непрерывные участки')

flat = saved_output('02_prices_volume.ipynb', 'Тот же close при объёме = 0')
quiet = int(re.search(r'Тот же close при объёме = 0\s+(\d+)', flat).group(1))
traded = int(re.search(r'Close не изменился при объёме > 0\s+(\d+)', flat).group(1))
WAFFLE = [round(100 * quiet / pairs), round(100 * traded / pairs)]
check(quiet + traded == windows.loc[1, 'exact_unchanged'] and WAFFLE == [18, 8], 'минуты без изменений')
check(round(windows.loc[1, 'exact_unchanged_pct']) == 26, 'неизменная цена')
check(round((symbols.zero_volume_pct * symbols.rows).sum() / symbols.rows.sum()) == 18, 'нулевой объём')
check(symbols.same_close_pct.gt(50).sum() == 30, 'тихие инструменты')
check(round(windows.loc[1, 'exact_within_0_1_pct']) == 65, 'малые движения')

early = rates.loc['Появились позже, первые 72 ч']
check(rates.events.iloc[:3].sum() == 160 and rates.pairs.iloc[:3].sum() == pairs and early.events == 74,
      'скачки')
JUMPS = [100 * early.pairs / pairs, 100 * early.events / 160]
check([round(JUMPS[0], 1), round(JUMPS[1])] == [2.6, 46], 'первые трое суток')
moves = table('moves_ge10pct')
first_days = moves[moves.first_after_oct01 & moves.hours_since_first.lt(72)]
check(len(moves) == 160 and len(first_days) == 74 and first_days.symbol.eq('IRYS').sum() == 42, 'скачки по инструментам')

# Инструменты с ценой и на начало 1 октября, и на конец 27 октября.
month = table('market_periods')
month = month[month.period.str.startswith('01') & month.period.str.endswith('27.10') & month['sample'].eq('fixed')].iloc[0]
FELL, FULL, MEDIAN = int(month.fell), int(month.symbols), float(month.median_pct)
check((FELL, FULL) == (155, 181) and -18 < MEDIAN < -17, 'изменение за месяц')
daily = table('market_days').median_fixed_pct
check((daily.lt(0).sum(), daily.gt(0).sum()) == (16, 10), 'дни снижения и роста')

# Сроки считаются по строкам, у которых есть окно из 64 минут.
horizons = table('window_horizons', 'minutes')
HORIZONS = {k: horizons.loc[k, ['exact_rise_pct', 'exact_unchanged_pct', 'exact_fall_pct']].tolist()
            for k in (1, 5, 15, 60, 240, 1440)}
check([round(HORIZONS[k][2]) for k in (240, 1440)] == [54, 59], 'доли снижений')
check(round(HORIZONS[1][1]) == 26, 'неизменная цена у строк с окном')

EVENT = top20.loc['2026-10-14 12:30:00+00:00']
check((EVENT.pairs, EVENT.fell, EVENT.unchanged, EVENT.rose) == (229, 225, 3, 1), 'общая минута')
check(activity.loc[[809, 810], 'zero_pct'].round().tolist() == [16, 7], 'метка времени')
check(round(rd.r2_all.median(), 4) == .9998, 'rd_value')
check(coverage.loc[['1D', '4h'], 'max_complete_per_symbol'].tolist() == [22, 151], 'число полных свечей')
peers = table('dependencies').r_with_others
check(len(peers) == 243 and peers.gt(0).sum() == 241, 'связь с остальным рынком')
check(len(list((root / 'tables').glob('*.csv'))) == 38, 'число таблиц')

# Окна модели по ответам 2engine, ноутбук 04.
causes = table('window_causes', 'cause')
frames = table('window_timeframes', 'window')
outages = table('window_outages', 'start_utc')
memory = table('window_rd_memory', 'span')
TOTAL = int(calendar.rows.sum())
LOST = int(causes.without_window.sum())
check(LOST == 126583 and round(100 * (TOTAL - LOST) / TOTAL, 1) == 98.5, 'строки с окном')
inner = causes.without_window['После пропуска внутри суток']
check(inner == 97677 and round(100 * inner / LOST) == 77 and files.inside.sum() == 9525, 'потери после пропусков')
runs = table('segments').sort_values(['symbol', 'start_utc'])
before = pd.to_datetime(runs.groupby('symbol').end_utc.shift())
start = pd.to_datetime(runs.start_utc)
short_gap = before.dt.normalize().eq(start.dt.normalize()) & ((start - before) / pd.Timedelta(minutes=1)).le(4)
check(74 < 100 * runs.rows.clip(upper=63)[short_gap].sum() / LOST < 76, 'окна после коротких пропусков')
nobody = outages[outages.min_with_window.eq(0)]
check(len(nobody) == 6 and nobody.index.str[8:10].tolist() == ['01', '06', '17', '19', '24', '24'], 'общие пропуски')
check(outages.loc['2026-10-19 17:43:00+00:00', ['minutes', 'symbols']].tolist() == [63, 225], 'пропуск 19 октября')
check(frames.own_windows[['1h', '4h', '1D']].tolist() == [48906, 0, 0], 'окна старших таймфреймов')
check([round(memory['median'][k], 2) for k in ('64 мин', '24 ч', '48 ч')] == [.22, .94, .95], 'rd_value и прошлые цены')
found = re.search(r'Скачков от 10% за минуту (\d+)\. Перед (\d+) из них',
                  saved_output('04_model_windows.ipynb', 'Скачков от 10% за минуту'))
check((int(found.group(1)), int(found.group(2))) == (160, 146), 'скачки и окна')
check(symbols.median_close.max() / symbols.median_close.min() > 1e6, 'масштаб цен')

# ---------------------------------------------------------------- примеры из исходных CSV
# Значения сохранены здесь, чтобы PDF собирался без архива. Если архив лежит рядом с ноутбуками
# или на уровень выше, примеры сверяются с ним. Столбец signal_barrier не читается.
DAY_FILE = 'raw/marketscreener/2026-10-19/MANTA.csv'
DAY_START = 1792368000000      # 19 октября 2026, 00:00 UTC, миллисекунды
# Сутки MANTA по минутам. Ряд — час, знак — минута: 0 нет строки, 1 close < open, 2 равны, 3 close > open.
DAY_CELLS = '''
332111333323111131113313113312323111313221332232113331111111
311333313311213222213121223122231323311331331331133322113111
131312331322111111111321333111311331331312311322331312131212
311133323313222211222233113222221311331113311123311322221321
332331331322122313333132111211223233221132332233332113112212
111323331321212222222232332323321333121133322221322223312222
233221331311112131311111233312333323313331222122223312231312
331331323111131331131233113131333133333113123313123211122232
313111311111131313321222311213221113332211113332133211332121
121331223211313223331213121311213332322223211211311132131311
132232123213213221123311331113113311133132131212333113123212
111133123313111313332323233122212112333223231121233322213131
323323331112233311211312131332121123132112112331232113132222
133312211311312322331322121122131212231133131133311132113111
111133312331133211233213133113111333211331313331113331123121
323331112232231313323323313223131313211112312122331331113222
113111313133333332133111313333133131112323222113332333333111
333311113113111333211332221221113112221100032112131223322222
331313332121121122123113123113333331321332223321311321333213
213331113333121223331213331131121312221313223211211113333213
333333111231223123121321113221121131213111313212121132213222
322322231232333321322233122321211131223213232222222222132322
333221333122233333131111231231333111313231132131222213211333
121332221122211111113232222213123121233322332313312212232213
'''.split()
EXAMPLE = {'timestamp': '1792384500000', 'symbol': 'MANTA', 'open': '0.06504', 'high': '0.06514',
           'low': '0.06501', 'close': '0.0651', 'volume': '15027.4', 'rd_value': '-0.8756417'}
# Четыре строки Q подряд: дата файла, метка времени в мс, время UTC и close.
Q_ROWS = [('2026-10-19', 1792424520000, '19.10 15:42', '0.12592'),
          ('2026-10-19', 1792424580000, '19.10 15:43', '0.1252'),
          ('2026-10-26', 1792972800000, '26.10 00:00', '0.0572'),
          ('2026-10-26', 1792972860000, '26.10 00:01', '0.05703')]
check(len(DAY_CELLS) == 24 and all(len(row) == 60 for row in DAY_CELLS), 'сутки MANTA')
# Отрезок тех же суток для рисунка про окно: 17:30–18:55 UTC. 0 — строки нет, 1 — строка без окна, 2 — окно есть.
DAY_ROW = ''.join(DAY_CELLS)
STRIP = ''.join('0' if DAY_ROW[i] == '0' else '1' if '0' in DAY_ROW[i - 63:i + 1] else '2'
                for i in range(17 * 60 + 30, 18 * 60 + 56))
check((STRIP.count('0'), STRIP.count('1'), STRIP.index('1'), len(STRIP)) == (3, 63, 13, 86), 'окно после пропуска')
check(DAY_CELLS[4][35] == '3' and DAY_CELLS[17][40:43] == '000', 'строка-пример')
check((Q_ROWS[2][1] - Q_ROWS[1][1]) // 60000 == 9137, 'пример Q')
check(round(100 * (float(Q_ROWS[2][3]) / float(Q_ROWS[1][3]) - 1)) == -54, 'пример Q')


def verify_examples():
    """Сверяет сохранённые примеры с исходными CSV. Без архива возвращает False."""
    sys.path.insert(0, str(root))
    import ms_data as ms
    cwd = Path.cwd()
    os.chdir(root)
    try:
        source = ms.locate()
    except FileNotFoundError:
        return False
    finally:
        os.chdir(cwd)

    def frame(read, name, sha):
        return pd.read_csv(BytesIO(ms.checked(read, name, sha)), usecols=ms.COLS, dtype=str,
                           keep_default_na=False)

    with ms.source(source) as (read, names):
        sha = ms.inventory(read, names)
        day = frame(read, DAY_FILE, sha)
        cells = [['0'] * 60 for _ in range(24)]
        for stamp, o, c in zip(day.timestamp.astype('int64'), day.open.astype(float), day.close.astype(float)):
            hour, minute = divmod((stamp - DAY_START) // 60000, 60)
            cells[hour][minute] = '3' if c > o else '1' if c < o else '2'
        check([''.join(row) for row in cells] == DAY_CELLS, 'сутки MANTA в архиве')
        row = day[day.timestamp.eq(EXAMPLE['timestamp'])].iloc[0]
        check(all(row[k] == v for k, v in EXAMPLE.items()), 'строка-пример в архиве')
        q = pd.concat([frame(read, f'raw/marketscreener/{d}/Q.csv', sha) for d in ('2026-10-19', '2026-10-26')],
                      ignore_index=True)
        stamps = q.timestamp.astype('int64').tolist()
        first = stamps.index(Q_ROWS[0][1])
        check(stamps[first:first + 4] == [r[1] for r in Q_ROWS], 'соседние строки Q в архиве')
        check(q.close.iloc[first:first + 4].tolist() == [r[3] for r in Q_ROWS], 'цены Q в архиве')
        between = [n for n in names if n.endswith('/Q.csv') and '2026-10-19' < n.split('/')[2] < '2026-10-26']
        check(not between, 'файлы Q между 19 и 26 октября')
    return True


# ---------------------------------------------------------------- текст и разметка
UP, DOWN, FLAT, FLAT_DARK = '#257de0', '#ec4647', '#c9cdd3', '#7f8792'
INK, GREY, RULE, HOLE, PRESENT = '#191919', '#5f6670', '#d9dce1', '#8d939c', '#e3e6eb'
NBSP = chr(160)
SHORT = (r'(в|во|к|ко|с|со|и|а|о|об|у|на|не|ни|по|за|из|от|до|но|же|ли|бы|то|их|он|мы|вы|её|ее|это|для|при|без'
         r'|над|под|про|или|что|как|так|чем|где|уже|ещё|еще|вот|нам|нет|все|всё|три|два|две|им|ей|т)')
UNITS = (r'(мс|млн|минут\w*|мин|суток|сутках|дн\w*|дат\w*|строк\w*|инструмент\w*|файл\w*|случа\w*|час\w*'
         r'|секунд\w*|свеч\w*|скачк\w*|мест\w*|пар\b|раз\b|из\b|UTC|октября|декабря|новых|тыс\b|чисел|столбц\w*)')


def typo(s):
    """Неразрывные пробелы в числах, после коротких слов и перед тире."""
    s = re.sub(r'(?<=\d) (?=\d{3}(?!\d))', NBSP, s)
    s = re.sub(r'(?<=\d) (?=' + UNITS + r'\b)', NBSP, s)
    s = s.replace(' — ', NBSP + '— ')
    for _ in range(2):
        s = re.sub(r'(?i)(?<![\w`*])' + SHORT + r' (?=\S)', lambda m: m.group(1) + NBSP, s)
    s = re.sub(r'(?<=[А-ЯA-Zа-яa-z]\.) (?=\d)', NBSP, s)
    s = re.sub(r'(?<=страница) (?=\d)', NBSP, s)
    s = s.replace('t − 1', f't{NBSP}−{NBSP}1').replace('t + 60', f't{NBSP}+{NBSP}60')
    return s.replace('R² = ', f'R²{NBSP}={NBSP}')


def md(s):
    """Мини-разметка: **жирный** и `код`. Слова с дефисом не переносятся."""
    s = typo(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    s = re.sub(r'(?<![\w`.])([\w–]+-\w+)', r'<span class="nw">\1</span>', s)
    s = re.sub(r'(\d+(?:,\d+)?–\d+(?:,\d+)?)', r'<span class="nw">\1</span>', s)
    s = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', s)
    return re.sub(r'`(.+?)`', r'<code>\1</code>', s)


def P(s, cls=''):
    return f'<p class="{cls}">{md(s)}</p>' if cls else f'<p>{md(s)}</p>'


# ---------------------------------------------------------------- рисунки (SVG, единица — миллиметр)
def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2f}mm" height="{h:.2f}mm" '
            f'viewBox="0 0 {w:.2f} {h:.2f}">{body}</svg>')


def tx(x, y, s, size=2.6, anchor='start', weight=400, fill=INK, mono=False):
    family = "'JetBrains Mono'" if mono else "'Golos Text'"
    s = s.replace('&', '&amp;').replace('<', '&lt;')
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
            f'fill="{fill}" font-family="{family}">{s}</text>')


def rect(x, y, w, h, fill, stroke=None, sw=0.2, dash=None):
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ''
    da = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"{st}{da}/>'


def line(x1, y1, x2, y2, stroke=INK, sw=0.25, dash=None):
    da = f' stroke-dasharray="{dash}"' if dash else ''
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linecap="butt"{da}/>')


def poly(pts, stroke=INK, sw=0.5, join='round'):
    d = ' '.join(f'{x:.2f},{y:.2f}' for x, y in pts)
    return (f'<polyline points="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linejoin="{join}" stroke-linecap="round"/>')


def hole(x, y, s):
    return rect(x + 0.1, y + 0.1, s - 0.2, s - 0.2, '#ffffff', HOLE, 0.2, '0.55 0.45')


def fig_schema():
    """Схема: цена, ответы модели направления, разворот и задержка."""
    W, H = 60.0, 42.6
    pitch, cs, x0, n = 2.5, 2.1, 1.2, 23
    peak, signal = 11, 15                     # разворот на границе клеток, сигнал через четыре клетки
    xp, xs = x0 + peak * pitch - 0.2, x0 + signal * pitch - 0.2
    yp, ysg = 6.2, 13.8
    up = [(x0, 24.6), (x0 + 2.8, 22.4), (x0 + 5.0, 23.7), (x0 + 8.4, 19.2), (x0 + 10.8, 20.6), (x0 + 14.4, 15.2),
          (x0 + 17.0, 16.6), (x0 + 21.0, 10.8), (x0 + 23.6, 12.2), (xp, yp)]
    down = [(xp + 3.3, 9.9), (xp + 5.5, 8.8), (xs, ysg), (xs + 2.5, 12.7), (xs + 6.2, 18.2),
            (xs + 8.7, 17.0), (xs + 13.2, 23.0), (xs + 15.6, 21.9), (xs + 19.0, 26.0)]
    b = [tx(x0, 3.2, 'цена', 2.45, fill=GREY),
         line(xp, yp, xp, 31.8, HOLE, 0.2, '0.7 0.6'), line(xs, ysg, xs, 31.8, HOLE, 0.2, '0.7 0.6'),
         poly(up + down, INK, 0.55),
         f'<circle cx="{xp:.2f}" cy="{yp}" r="1.15" fill="#fff" stroke="{INK}" stroke-width="0.5"/>',
         tx(xp - 2.2, 4.7, 'разворот', 2.6, 'end', 700),
         f'<circle cx="{xs:.2f}" cy="{ysg}" r="1.15" fill="{INK}"/>',
         tx(xs + 2.6, 8.0, 'сигнал', 2.6, 'start', 700), tx(xs + 2.6, 11.2, 'модели', 2.6, 'start', 700)]
    yb = 28.9
    b += [line(xp, yb, xs, yb, INK, 0.45), line(xp, yb - 0.9, xp, yb + 0.9, INK, 0.45),
          line(xs, yb - 0.9, xs, yb + 0.9, INK, 0.45), tx((xp + xs) / 2, yb - 1.5, 'задержка', 2.4, 'middle', 500)]
    ys = 32.3
    b += [rect(x0 + i * pitch, ys, cs, cs, UP if i < signal else DOWN) for i in range(n)]
    b += [tx(x0, ys + cs + 3.3, 'модель говорит «вверх»', 2.45),
          tx(x0 + n * pitch - 0.4, ys + cs + 3.3, '«вниз»', 2.45, 'end'),
          tx(x0 + n * pitch - 0.4, ys + cs + 6.6, 'время', 2.3, 'end', fill=GREY)]
    return svg(W, H, ''.join(b))


def fig_minute():
    """Схема одной минуты по четырём ценам строки-примера. Путь между точками условный."""
    W, H = 54.0, 38.4
    xl, xr, yt, ybot = 11.5, 42.5, 6.6, 25.6
    o, h, l, c = (float(EXAMPLE[k]) for k in ('open', 'high', 'low', 'close'))

    def y(p):
        return ybot - (p - l) / (h - l) * (ybot - yt)

    pts = [(xl, y(o)), (xl + 3.5, y(0.065055)), (xl + 6.5, y(0.06502)), (xl + 9.5, y(l)), (xl + 12.5, y(0.065045)),
           (xl + 15.5, y(0.06503)), (xl + 18.5, y(0.06509)), (xl + 21.5, y(h)), (xl + 24.0, y(0.065115)),
           (xl + 26.5, y(0.06513)), (xl + 28.8, y(0.06508)), (xr, y(c))]
    b = [rect(xl, yt - 3.0, xr - xl, ybot - yt + 6.0, '#f3f5f7'), poly(pts, INK, 0.5)]
    b += [f'<circle cx="{px:.2f}" cy="{py:.2f}" r="1.0" fill="{INK}"/>'
          for px, py in ((xl, y(o)), (xl + 9.5, y(l)), (xl + 21.5, y(h)), (xr, y(c)))]
    b += [tx(xl - 1.8, y(o) + 0.9, 'open', 2.5, 'end', 500, mono=True),
          tx(xl + 9.5, y(l) + 3.7, 'low', 2.5, 'middle', 500, mono=True),
          tx(xl + 21.5, y(h) - 1.9, 'high', 2.5, 'middle', 500, mono=True),
          tx(xr + 1.8, y(c) + 0.9, 'close', 2.5, 'start', 500, mono=True)]
    ya = ybot + 5.0
    b += [line(xl, ya, xr, ya, HOLE, 0.25), line(xl, ya - 0.8, xl, ya + 0.8, HOLE, 0.25),
          line(xr, ya - 0.8, xr, ya + 0.8, HOLE, 0.25),
          tx(xl, ya + 4.0, 'начало минуты', 2.3, 'middle', fill=GREY), tx(xr, ya + 4.0, 'конец минуты', 2.3, 'middle', fill=GREY)]
    return svg(W, H, ''.join(b))


def fig_matrix():
    """Сутки одного инструмента: 24 ряда по 60 клеток."""
    pitch, cs, left, top = 2.7, 2.3, 10.0, 4.6
    color = {'1': DOWN, '2': FLAT, '3': UP}
    b = []
    for r, row in enumerate(DAY_CELLS):
        for c, v in enumerate(row):
            x, y = left + c * pitch, top + r * pitch
            b.append(hole(x, y, cs) if v == '0' else rect(x, y, cs, cs, color[v]))
    b.append(rect(left + 35 * pitch - 0.45, top + 4 * pitch - 0.45, cs + 0.9, cs + 0.9, 'none', INK, 0.5))
    b += [tx(left - 1.6, top + r * pitch + cs * 0.82, f'{r:02d}:00', 2.25, 'end', fill=GREY) for r in range(0, 24, 3)]
    b += [tx(left + c * pitch, top - 1.5, f'{c:02d} мин', 2.25, fill=GREY) for c in (0, 15, 30, 45)]
    return svg(left + 60 * pitch, top + 24 * pitch, ''.join(b))


def fig_calendar():
    have = {int(d[-2:]) for d in dates}
    W = 172.0
    pitch = W / 31
    cs = pitch - 0.9
    b = []
    for d in range(1, 32):
        x = (d - 1) * pitch
        if d in have:
            b += [rect(x, 0, cs, cs, PRESENT), tx(x + cs / 2, cs / 2 + 0.95, str(d), 2.5, 'middle', 500)]
        else:
            b += [rect(x + 0.1, 0.1, cs - 0.2, cs - 0.2, '#fff', HOLE, 0.22, '0.7 0.55'),
                  tx(x + cs / 2, cs / 2 + 0.95, str(d), 2.5, 'middle', 400, HOLE)]
    return svg(W, cs + 0.2, ''.join(b))


def fig_tear():
    """Четыре строки Q подряд и разрыв между второй и третьей."""
    W, H = 62.0, 41.0
    xs, xt, xc = 1.0, 11.5, 61.0

    def row(y, t, c, strong=False):
        w, f = (500, INK) if strong else (400, GREY)
        return (tx(xs, y, 'Q', 2.75, weight=w, mono=True, fill=f) + tx(xt, y, t, 2.75, weight=w, mono=True, fill=f)
                + tx(xc, y, c, 2.75, 'end', weight=w, mono=True, fill=f))

    def zig(y):
        pts, x, up = [], 0.0, True
        while x <= W + 0.01:
            pts.append((x, y - 0.9 if up else y + 0.9))
            x, up = x + 2.0, not up
        return poly(pts, HOLE, 0.3, join='miter')

    b = [tx(xs, 3.2, 'symbol', 2.25, fill=GREY, mono=True), tx(xt, 3.2, 'время, UTC', 2.25, fill=GREY),
         tx(xc, 3.2, 'close', 2.25, 'end', fill=GREY, mono=True), line(0, 4.8, W, 4.8, RULE, 0.25),
         row(9.4, Q_ROWS[0][2], Q_ROWS[0][3]), row(14.6, Q_ROWS[1][2], Q_ROWS[1][3], True),
         zig(18.6), zig(27.4), tx(W / 2, 24.0, 'строк нет 6 суток и 8 часов', 2.55, 'middle', 500),
         row(32.6, Q_ROWS[2][2], Q_ROWS[2][3], True), row(37.8, Q_ROWS[3][2], Q_ROWS[3][3])]
    return svg(W, H, ''.join(b))


def fig_waffle():
    """100 минут: нулевой объём, объём есть и цена та же, цена изменилась."""
    quiet_n, traded_n = WAFFLE
    pitch, cs = 3.55, 3.0
    lx = 10 * pitch + 2.6

    def cell(x, y, kind):
        if kind == 'out':
            return rect(x + 0.1, y + 0.1, cs - 0.2, cs - 0.2, '#fff', FLAT, 0.22)
        return rect(x, y, cs, cs, FLAT_DARK if kind == 'dark' else FLAT)

    def legend_row(y, kind, count, first, second=None):
        out = cell(lx, y, kind) + tx(lx + cs + 1.6, y + 2.55, str(count), 3.0, weight=700)
        out += tx(lx, y + 6.6, first, 2.4, fill=GREY)
        return out + (tx(lx, y + 9.7, second, 2.4, fill=GREY) if second else '')

    b = []
    for i in range(100):
        r, c = divmod(i, 10)
        kind = 'dark' if i < quiet_n else 'mid' if i < quiet_n + traded_n else 'out'
        b.append(cell(c * pitch, r * pitch, kind))
    b += [legend_row(0, 'dark', quiet_n, 'объём равен нулю'),
          legend_row(11.6, 'mid', traded_n, 'объём есть,', 'цена та же'),
          legend_row(26.2, 'out', 100 - quiet_n - traded_n, 'цена изменилась')]
    return svg(62.0, 10 * pitch - (pitch - cs), ''.join(b))


def fig_jumps():
    W = 62.0

    def bar(y, title, pct, label):
        return (tx(0, y, title, 2.45, fill=GREY) + rect(0, y + 1.7, W, 4.2, PRESENT)
                + rect(0, y + 1.7, W * pct / 100, 4.2, INK) + tx(W * pct / 100 + 1.5, y + 4.9, label, 2.9, weight=700))

    b = [tx(0, 2.6, 'Трое суток после появления в архиве', 2.6, weight=700),
         bar(8.2, 'их доля во всех парах соседних минут', JUMPS[0], '2,6%'),
         bar(20.4, 'их доля во всех скачках от 10% за минуту', JUMPS[1], '46%')]
    return svg(W, 27.0, ''.join(b))


def fig_grid(down, same, up, per_row=20, pitch=3.1, cs=2.6):
    """Клетка — один инструмент."""
    total = down + same + up
    b = [rect(i % per_row * pitch, i // per_row * pitch, cs, cs,
              DOWN if i < down else FLAT if i < down + same else UP) for i in range(total)]
    rows = (total + per_row - 1) // per_row
    return svg(per_row * pitch - (pitch - cs), rows * pitch - (pitch - cs), ''.join(b))


def legend(items):
    out = []
    for color, label in items:
        if color == 'hole':
            style = f'background:#fff;outline:0.22mm dashed {HOLE};outline-offset:-0.22mm'
        elif color == 'frame':
            style = f'background:#fff;outline:0.5mm solid {INK};outline-offset:-0.5mm'
        else:
            style = f'background:{color}'
        out.append(f'<span class="lg"><span class="sw" style="{style}"></span>{md(label)}</span>')
    return '<div class="legend">' + ''.join(out) + '</div>'


def fig_timeline():
    """Какие строки известны в момент сигнала."""
    W, H = 172.0, 29.5
    cw, y0, ch = 43.0, 5.2, 8.6
    now = 2 * cw + cw * 40 / 60
    b = []
    for i, label in enumerate(['13:28', '13:29', '13:30', '13:31']):
        x = i * cw
        if i < 2:
            b.append(rect(x + 0.3, y0, cw - 0.6, ch, PRESENT))
        elif i == 2:
            b += [rect(x + 0.3, y0, now - x - 0.3, ch, PRESENT),
                  rect(now, y0 + 0.12, x + cw - 0.3 - now - 0.12, ch - 0.24, '#fff', HOLE, 0.24, '0.8 0.6')]
        else:
            b.append(rect(x + 0.42, y0 + 0.12, cw - 0.84, ch - 0.24, '#fff', HOLE, 0.24, '0.8 0.6'))
        b.append(tx(x + 2.2, y0 + 5.4, f'строка {label}', 2.75, weight=500))
    b += [line(now, y0 - 1.0, now, y0 + ch + 1.0, INK, 0.55), tx(now, y0 - 2.0, 'сейчас 13:30:40', 2.6, 'middle', 700)]
    yt = y0 + ch + 3.4
    for i, label in enumerate(['13:28:00', '13:29:00', '13:30:00', '13:31:00', '13:32:00']):
        anchor = 'start' if i == 0 else 'end' if i == 4 else 'middle'
        b.append(tx(min(max(i * cw, 0.3), W - 0.3), yt, label, 2.3, anchor, fill=GREY))
    yb = yt + 2.2

    def brace(xa, xb, first, second):
        return (line(xa + 0.6, yb, xb - 0.6, yb, INK, 0.3) + line(xa + 0.6, yb - 0.8, xa + 0.6, yb, INK, 0.3)
                + line(xb - 0.6, yb - 0.8, xb - 0.6, yb, INK, 0.3) + tx(xa + 0.6, yb + 4.0, first, 2.6, weight=600)
                + tx(xa + 0.6, yb + 7.4, second, 2.4, fill=GREY))

    b += [brace(0, 2 * cw, 'закрытые минуты', 'в признаки годятся только они, когда строка дошла'),
          brace(2 * cw, 3 * cw, 'минута ещё идёт', 'close и rd_value не готовы'),
          brace(3 * cw, 4 * cw, 'будущее', 'в признаки не попадает')]
    return svg(W, H, ''.join(b))


def fig_window():
    """Окно модели: 64 минуты по шесть чисел."""
    fields = ['rd_value', 'open', 'high', 'low', 'close', 'volume']
    left, pitch, cs, top = 17.4, 2.415, 1.95, 5.0
    b = [tx(left, 3.2, 'строка 0, самая старая минута', 2.3, fill=GREY),
         tx(left + 63 * pitch + cs, 3.2, 'строка 63, последняя минута', 2.3, 'end', fill=GREY)]
    for r, name in enumerate(fields):
        y = top + r * pitch
        b.append(tx(left - 1.9, y + cs * 0.84, name, 2.15, 'end', 500, mono=True))
        b += [rect(left + c * pitch, y, cs, cs, FLAT_DARK if c == 63 else PRESENT) for c in range(64)]
    yb = top + 6 * pitch + 2.3
    b += [tx(left, yb, 'windowStartTimestamp', 2.3, weight=500, mono=True),
          tx(left + 63 * pitch + cs, yb, 'windowEndTimestamp', 2.3, 'end', 500, mono=True),
          tx(left + 32 * pitch, yb, 'время строки i = начало окна + i × 60 000 мс', 2.3, 'middle', fill=GREY)]
    return svg(172.0, yb + 0.9, ''.join(b))


def fig_warmup():
    """MANTA 19 октября: после трёх пропущенных минут окна нет 63 минуты."""
    n = len(STRIP)
    pitch = 172.0 / n
    cs, top = pitch - 0.38, 4.4
    first, dark = STRIP.index('0'), STRIP.index('1')
    b = []
    for i, v in enumerate(STRIP):
        x = i * pitch
        b.append(hole(x, top, cs) if v == '0' else rect(x, top, cs, cs, INK if v == '1' else PRESENT))
    back = dark + STRIP.count('1')
    b += [tx(first * pitch + 1.5 * pitch, 3.0, 'нет 17:40–17:42', 2.3, 'middle', 500),
          tx((dark + back) / 2 * pitch, 3.0, '63 минуты без окна', 2.3, 'middle', 700)]
    yt = top + cs + 3.0
    b += [tx(0, yt, '17:30', 2.25, fill=GREY), tx(dark * pitch, yt, '17:43', 2.25, fill=GREY),
          tx(back * pitch, yt, '18:46', 2.25, fill=GREY), tx(172.0, yt, '18:55', 2.25, 'end', fill=GREY)]
    return svg(172.0, yt + 0.9, ''.join(b))


def fig_horizons():
    """Знак изменения цены на шести сроках из window_horizons.csv."""
    rows = [(1, 'через 1 минуту'), (5, 'через 5 минут'), (15, 'через 15 минут'), (60, 'через 1 час'),
            (240, 'через 4 часа'), (1440, 'через сутки')]
    W, xb, bw = 172.0, 30.0, 80.0
    xn = [125.0, 153.0, 172.0]
    rh, bh, y0, gap = 5.5, 3.7, 7.4, 0.35
    b = []
    for (color, label, width), x in zip([(UP, 'выросла', 11.0), (FLAT, 'не изменилась', 20.0), (DOWN, 'упала', 8.0)], xn):
        b += [tx(x, 2.75, label, 2.45, 'end', fill=GREY), rect(x - width - 3.4, 0.55, 2.4, 2.4, color)]
    for i, (k, label) in enumerate(rows):
        rise, same, fall = HORIZONS[k]
        y = y0 + i * rh
        wu, wf, wd = bw * rise / 100, bw * same / 100, bw * fall / 100
        b += [tx(0, y + 3.1, label, 2.75), rect(xb, y, wu - gap, bh, UP)]
        if wf > 0.9:
            b += [rect(xb + wu, y, wf - gap, bh, FLAT), rect(xb + wu + wf, y, wd, bh, DOWN)]
        else:
            b += [rect(xb + wu, y, max(wf, 0.3), bh, FLAT), rect(xb + wu + max(wf, 0.3) + gap, y, wd - gap, bh, DOWN)]
        for v, x in zip((rise, same, fall), xn):
            b.append(tx(x, y + 3.15, (f'{v:.1f}'.replace('.', ',') if v < 1 else f'{v:.0f}') + '%', 2.9, 'end', 600))
    n = len(rows)
    b += [line(xb + bw / 2, y0 - 1.2, xb + bw / 2, y0 + n * rh - 1.0, INK, 0.2, '0.6 0.6'),
          tx(xb + bw / 2, y0 + n * rh + 1.9, '50%', 2.2, 'middle', fill=GREY)]
    return svg(W, y0 + n * rh + 2.4, ''.join(b))


# ---------------------------------------------------------------- страницы
def page(number, body):
    return (f'<section class="page"><div class="body">{body}</div>\n<div class="foot">'
            f'<span>Справка по данным MarketScreener, версия {VERSION}</span><span>{number} из {PAGES}</span></div></section>')


def problem(number, title, figure, paragraphs, caption=None):
    cap = f'<div class="cap">{md(caption)}</div>' if caption else ''
    text = ''.join(P(p) for p in paragraphs)
    return (f'<div class="prob"><h2><span class="pn">{number}</span>{md(title)}</h2>\n<div class="prow">'
            f'<div class="pfig">{figure}{cap}</div><div class="ptxt">{text}</div></div></div>')


def stage(number, title, items):
    rows = ''.join(f'<li>{md(i)}</li>' for i in items)
    return f'<div class="stage"><h3><span class="sq">{number}</span>{md(title)}</h3><ul class="chk">{rows}</ul></div>'


def first_page():
    stages = [
        'Проверить данные, подготовить разметку, обучить модель направления на минутных данных (1m) и сравнить её с базовыми вариантами на отложенном периоде.',
        'Собрать из минут интервалы крупнее и перенести на них модель направления. Длину интервала называют таймфреймом: 5m и 15m — минуты, 1h и 4h — часы, 1D — сутки.',
        'Сделать и проверить поиск разворотов на 1m.',
        'Проверить поиск разворотов на старших таймфреймах, оценить качество и задержку.',
        'Собрать из ответов двух моделей один сигнал и проверить его передачу в тестовый контур.',
    ]
    rows = ''.join(f'<li><span class="sq">{i}</span><span>{md(s)}</span></li>' for i, s in enumerate(stages, 1))
    return f'''
<div class="kicker"><span>Кейс 2 «MarketScreener», партнёр 2engine</span><span>Версия {VERSION}, {DATE}</span></div>
<h1 class="title">Справка по данным MarketScreener</h1>
{P('Мы проверили, годятся ли данные 2engine для обучения моделей, честной проверки и работы в сервисе. Файлы целые, но из-за шести особенностей модель легко обучить или проверить неправильно. Ниже особенности, ответы 2engine и действия по этапам.', 'lead')}
<h1>Какая задача стоит</h1>
<div class="two">
 <div class="main">
  {P('MarketScreener — сервис нашего партнёра, компании 2engine. Он следит за ценами сотен биржевых инструментов. Нам нужно научить его двум вещам.')}
  {P('**Направление.** Куда идёт цена инструмента: вверх или вниз.')}
  {P('**Разворот.** Момент, когда рост сменился падением или падение ростом. Время от разворота до сигнала модели называют задержкой. Чем она меньше, тем лучше.')}
 </div>
 <div class="side">{fig_schema()}</div>
</div>
<h3 class="sub">Пять этапов кейса</h3>
<ol class="stages">{rows}</ol>
{P('Каждый этап можно сдать и защитить отдельно. Итог проекта — запускаемый inference-сервис с моделями, кодом, инструкцией, отчётом по метрикам и интеграционными тестами.', 'wide2')}
<h1 class="h1b">Зачем это бизнесу</h1>
{P('На бирже зарабатывают на движении цены: покупают, когда ждут роста, и продают, когда ждут падения. Тем, кто торгует, всё время нужны два ответа: куда сейчас идёт цена и не закончилось ли это движение.', 'wide2')}
{P('Следить за сотнями инструментов вручную нельзя. В нашем архиве 243 инструмента дают больше 300 тысяч новых строк в сутки, торги идут и ночью, и в выходные. MarketScreener должен смотреть на рынок за человека и подсказывать, где цена идёт в одну сторону и где движение сменилось. Точный сценарий в кейсе не описан, это первый вопрос к партнёру. Но польза подсказки при любом сценарии зависит от двух свойств.', 'wide2')}
<div class="req2">
 {P('**Точность.** Ошибочная подсказка может стоить пользователю денег. Сигнал должен работать лучше простых правил вроде «всегда вниз», поэтому в кейсе модель сравнивают с базовыми вариантами.')}
 {P('**Скорость.** Поздняя подсказка бесполезна. О развороте нужно узнать, пока на него ещё можно отреагировать, поэтому вместе с качеством в кейсе измеряют задержку.')}
</div>'''


def second_page():
    notes = {'timestamp': 'минута 04:35 UTC, 19 октября', 'symbol': 'код инструмента',
             'open': 'цена в начале минуты', 'high': 'самая высокая цена за минуту', 'low': 'самая низкая',
             'close': 'цена в конце минуты', 'volume': 'объём торгов, единицы не описаны',
             'rd_value': 'показатель 2engine без описания'}
    rows = ''.join(f'<tr class=""><td class="f">{k}</td><td class="v">{v}</td><td class="d">{md(notes[k])}</td></tr>'
                   for k, v in EXAMPLE.items())
    rows += ('<tr class="ban"><td class="f">signal_barrier</td><td class="v">не читаем</td>'
             f'<td class="d">{md("запрещён условиями кейса")}</td></tr>')
    steps = [('Целостность', '5 698 файлов сошлись с контрольными суммами'),
             ('Формат', '8,2 млн строк без ошибок формата'),
             ('Время', '1 847 разрывов, 2 090 непрерывных участков'),
             ('Цена и объём', 'нулевой объём, скачки, рост и падение'),
             ('Весь рынок', 'общие движения, метка времени, `rd_value`'),
             ('Окна модели', 'у 98,5% строк есть окно из 64 минут')]
    done = ''.join(f'<li><span class="sq">{i}</span><b>{t}</b><span>{md(d)}</span></li>' for i, (t, d) in enumerate(steps, 1))
    return f'''
<h1>Что мы получили</h1>
{P('Для работы 2engine передал архив с историей цен за октябрь 2026 года: 5 698 CSV-файлов, по одному на инструмент за сутки. Всего 243 инструмента, 26 дней и 8,2 млн строк. По названиям это в основном криптовалюты, они торгуются круглосуточно. Справочника инструментов в архиве нет.', 'wide')}
<div class="fig">{fig_calendar()}<div class="cap">{md('Дни октября. Серые есть в архиве. За 16-е пропуск подтверждён 2engine, последний успешный экспорт был за 27-е.')}</div></div>
{P('Одна строка — одна минута торгов одного инструмента. В трейдинге такую запись называют свечой. Вот настоящая строка из архива.', 'wide')}
<div class="passport">
 <div class="pm">{fig_minute()}<div class="cap">{md('Цена внутри минуты (схема)')}</div></div>
 <table class="pt">{rows}</table>
</div>
<h3 class="sub">Так выглядят одни сутки одного инструмента</h3>
<div class="fig">{fig_matrix()}
{legend([(UP, 'цена за минуту выросла'), (DOWN, 'упала'), (FLAT, 'не изменилась'), ('hole', 'строки нет'), ('frame', 'строка из примера')])}
<div class="cap">{md('MANTA, 19 октября. Каждая клетка — одна минута, каждый ряд — один час. Цвет сравнивает `close` и `open` одной минуты. Готовых меток «вверх», «вниз» или «разворот» в архиве нет, разметку команда делает сама.')}</div></div>
<h1 class="h1b">Что было проделано</h1>
<ol class="steps">{done}</ol>
{P('Расчёты сделаны в pandas, лежат в четырёх ноутбуках и воспроизводятся на исходном архиве. Проблемы начинаются, когда на этих данных обучают и проверяют модель. Их шесть, о них две следующие страницы.', 'wide2')}'''


def third_page():
    one = problem(1, 'Во времени есть дыры', fig_tear(), [
        'Нет пяти дней октября. В остальные дни у инструментов пропадают отдельные минуты, а три инструмента пропадали больше чем на сутки, дольше всех Q, на шесть суток. В архиве 1 847 мест, где соседние строки одного инструмента разделяет больше минуты.',
        '**Почему это важно.** `shift(1)` берёт предыдущую строку, сколько бы времени до неё ни прошло. У инструмента Q между соседними строками шесть суток, и расчёт покажет падение на 54% за одну минуту. Метка класса и признаки на такой паре ложные.',
        '**Что делать.** Сравнивать только строки одного инструмента, у которых `timestamp` отличается ровно на 60 000 мс. Таких пар 8 181 987, потери почти нет. README архива запрещает молча заполнять разрывы и соединять их края. Отдельно 2engine требует 64 минуты подряд в окне модели (страница 5).',
    ], 'Четыре строки инструмента Q, идущие подряд')
    two = problem(2, 'В каждой четвёртой минуте цена не меняется', fig_waffle(), [
        'В 18 минутах из 100 объём равен нулю и цена та же, что минутой раньше. Были ли в такие минуты сделки, по архиву не узнать. Ещё в 8 минутах объём есть, но цена осталась прежней. Итого в 26 минутах из 100 цена закрытия не изменилась.',
        '**Почему это важно.** У ответа «вверх или вниз» появляется третий исход: «не изменилась». На минутах это каждый четвёртый пример. У 30 инструментов цена стоит больше чем в половине минут, и разворотом у них легко посчитать дрожание цены на один шаг.',
        '**Что делать.** До разметки решить, каким будет ответ при нулевом изменении. Качество модели считать отдельно для тихих и активных инструментов.',
    ], '100 минут в среднем по архиву. Сравниваются цены закрытия соседних минут')
    three = problem(3, 'Инструменты появляются и исчезают, после появления цена скачет', fig_jumps(), [
        '1 октября в архиве 191 инструмент, 27 октября — 238. За месяц появились 52, исчезли 5, ещё 3 пропадали и вернулись. Цена 160 раз менялась на 10% и больше за одну минуту. 74 раза это было в первые трое суток после появления инструмента, из них 42 раза у IRYS.',
        '**Почему это важно.** Несколько строк с изменением на десятки процентов заметно сдвигают и обучение, и средние метрики. Список 2engine меняется. Появление в архиве не равно появлению на бирже. Сервис будет получать инструменты, которых не было в обучении.',
        '**Что делать.** Первые трое суток после появления инструмента оценивать отдельно. В сервисе предусмотреть инструмент без истории.',
    ])
    return f'''
<h1>Проблемы в данных и почему они важны</h1>
{P('У каждой проблемы три части: что видно в данных, чем это грозит модели и что делать.', 'wide2')}
{one}{two}{three}'''


def fourth_page():
    four = problem(4, 'За месяц подешевело большинство инструментов',
                   fig_grid(FELL, 0, FULL - FELL) + legend([(DOWN, '155 подешевели'), (UP, '26 подорожали')]), [
        'Из 181 инструмента с ценами на начало и на конец периода 155 закончили месяц дешевле, чем начали. Половина потеряла больше 17% цены. По дням картина смешанная: в 16 днях из 26 цены в целом снижались, в 10 росли.',
        '**Почему это важно.** Модель может выучить только то, что цена падает. Через сутки цена оказывалась ниже в 59% случаев, через четыре часа в 54%, поэтому правило «всегда вниз» выглядит на этом архиве неплохо без всякого обучения. Долгого роста в архиве нет, проверить модель на нём нечем.',
        '**Что делать.** В отчёте рядом с моделью всегда показывать правило «всегда вниз». Попросить у 2engine историю, где рынок растёт.',
    ], 'Каждая клетка — один инструмент. Цвет показывает, что стало с его ценой с 1 по 27 октября.')
    five = problem(5, 'Инструменты двигаются вместе',
                   fig_grid(int(EVENT.fell), int(EVENT.unchanged), int(EVENT.rose))
                   + legend([(DOWN, '225 подешевели'), (FLAT, '3 без изменений'), (UP, '1 подорожал')]), [
        '14 октября в 12:30 UTC за одну минуту подешевели 225 инструментов из 229. На это время в США был назначен выход данных по инфляции. Так бывает редко, но в среднем за месяц у 241 инструмента из 243 цена двигалась в ту же сторону, что у остальных.',
        '**Почему это важно.** 229 строк этой минуты описывают одно событие. Похожи и соседние окна одного инструмента: 63 минуты из 64 у них общие. При случайном делении на обучение и проверку одно событие попадёт в обе части, и метрика на проверке выйдет завышенной.',
        '**Что делать.** Делить данные по времени. До выбранной даты идёт обучение, после неё проверка, граница одна для всех инструментов. Этого же требует кейс.',
    ], 'Каждая клетка — один инструмент. Цвет показывает, что стало с ценой за одну минуту, 14 октября в 12:30 UTC.')
    six = f'''<div class="prob"><h2><span class="pn">6</span>{md('Строка минуты готова только после её конца')}</h2>
<div class="fig tl">{fig_timeline()}</div>
<div class="cols2">
 <div>
  {P('Метка времени в строке, судя по данным, означает начало минуты. Тогда строка 13:30 готова не раньше 13:31:00. Косвенный признак: по будням в 13:30 UTC открывается биржа в Нью-Йорке, и доля минут с нулевым объёмом падает с 16% в строке 13:29 до 7% в строке 13:30. 2engine смысл метки не подтвердил.')}
  {P('Показатель `rd_value` ведёт себя так, будто считается по ценам своей же минуты. Вне границ пятиминуток его изменение почти повторяет изменение средней из четырёх цен строки: медианный R² по инструментам и дням 0,9998. Формулу это не раскрывает.')}
 </div>
 <div>
  {P('**Почему это важно.** Если модель предсказывает, чем закончится минута t, и получает на вход `close` или `rd_value` этой же минуты, ответ уже лежит во входных данных. На проверке качество будет прекрасным, а в работе сервиса этих значений в нужный момент ещё нет. Это утечка данных.')}
  {P('**Что делать.** В признаки брать только минуты, которые закрылись и уже дошли до сервиса. Когда приходит строка, неизвестно: задержку, особенно для `rd_value`, 2engine не гарантирует (страница 5). Столбец `signal_barrier` не читать совсем, он запрещён условиями кейса.')}
 </div>
</div></div>'''
    return four + five + six


def answers_page():
    states = [('READY', 'null', 'окно готово'),
              ('WARMUP', 'not_enough_points', 'недостаточно точек'),
              ('WARMUP', 'gap_detected', 'пропущены минуты'),
              ('WARMUP', 'stale_data', 'данные устарели'),
              ('WARMUP', 'missing_joined_rows', 'нет объединённых данных')]
    rows = ''.join(f'<tr><td class="st">{a}</td><td class="st">{b}</td><td>{md(c)}</td></tr>' for a, b, c in states)
    short = [
        '**Отложенный период.** Правила подтверждены: делить по времени или walk-forward, не перемешивать, не подбирать параметры по этому периоду. Кто его выделит, не решено.',
        '**Пропущенные дни.** 16 октября — подтверждённый пропуск. Последний успешный экспорт был за 27 октября. Оснований считать, что дни убрали намеренно, нет.',
        '**Доступ и NDA.** API есть, доступ дадут после подтверждения соглашений о передаче прав и NDA. Агрегированные графики показывать можно. Про строки архива и внешние AI-сервисы ответа нет, это нужно уточнить.',
        '**Инструменты.** В данных и в API будут короткие тикеры вроде ASTR, без обезличенных кодов. Список меняется по watchlist партнёра.',
    ]
    strip_legend = legend([(PRESENT, 'окно есть'), (INK, 'строка есть, окна нет'), ('hole', 'строки нет')]).replace(
        '<div class="legend">', '<div class="legend"><span class="lgt">' + md('MANTA, 19 октября. Клетка — минута.') + '</span>')
    return f'''
<h1>Что ответил 2engine</h1>
{P('Главное в ответах партнёра — в каком виде модель получает данные.', 'wide2')}
<div class="ans"><h2>{md('Модель получает окно из 64 минут подряд')}</h2>
<div class="fig">{fig_window()}<div class="cap">{md('Окно одного инструмента. Все окна приходят одним пакетом, DS-конвертом версии `model-window-64x6-v1`.')}</div></div>
{P('Сервис 2engine отдаёт модели по каждому инструменту последние 64 минуты, от старой к новой, по шесть чисел в каждой. Время строки считается от начала окна. **Пропуски запрещены.** Августовское ТЗ их допускало, боевой API такие окна отклоняет, локальный обработчик и текущее обучение 2engine пока могут принимать. Решено требовать 64 минуты подряд и в обучении, и в API.')}
<div class="fig strip">{fig_warmup()}{strip_legend}</div>
{P('**Как это видно в архиве.** Одна пропущенная минута оставляет инструмент без окна на следующие 63 минуты. Окно есть у 98,5% строк, три четверти остальных идут за пропусками в одну-три минуты. Пропуск 19 октября был общим: до 18:45 окна не было ни у одного из 225 инструментов, за месяц таких случаев четыре. Это подсчёт по архиву, состояние окна в самом сервисе по CSV не узнать.')}
</div>
<div class="ans"><h2>{md('Состояния окна')}</h2>
<div class="staterow">
 <table class="stt"><tr class="qh"><td>Состояние</td><td>Причина</td><td>Что это</td></tr>{rows}</table>
 {P('При `WARMUP` сигнала быть не должно. Данные считаются устаревшими, когда последней точке больше 15 минут. До этого окно может оставаться `READY`, поэтому сервису нужно самому сверять `windowEndTimestamp` с часами.')}
</div></div>
<div class="ans"><h2>{md('`rd_value` в архиве и в API может отличаться')}</h2>
<div class="cols2">
 {P('По ответу 2engine точная задержка `rd_value` не установлена. Исторические значения могут пересчитываться, а готовые суточные CSV не перезаписываются. Архивный CSV и выдача `/training-dataset` при одинаковых свечах уже расходились. Модель учится на архиве, а работать будет со значениями из API.')}
 {P('Уровень поля ведёт себя как отклонение цены от её средней за сутки-двое, корреляция 0,94–0,95. С ценами внутри окна он связан слабо, 0,22. Поможет ли это модели, не проверялось. **Что делать.** Обучить модель с `rd_value` и без него. Получив доступ к API, сверить ответы с суточным CSV за тот же день.')}
</div></div>
<div class="ans last"><h2>{md('Коротко об остальном')}</h2>
<div class="cols2 shorts">{''.join(P(p) for p in short)}</div></div>'''


def stages_page():
    one = stage(1, 'Направление на 1m', [
        'Пример для обучения — окно из 64 минут подряд и согласованная метка направления. Строки без окна не брать, их 1,5%.',
        'Решить, что отвечать при неизменной цене: в 26% минут она не меняется.',
        'Делить по времени, одной датой для всех инструментов. Примеры, у которых окно или ответ пересекают границу, из обучения убрать.',
        'Для предварительной проверки отложить последние дни, например 23–27 октября. В EDA они уже изучены, для итоговой оценки нужен новый период.',
        'Обучить два варианта: с `rd_value` и без него. `signal_barrier` не загружать.',
        'Признаки строить на относительных изменениях внутри окна. Цены инструментов различаются в миллионы раз.',
    ])
    two = stage(2, 'Таймфреймы 5m, 15m, 1h, 4h, 1D', [
        'Рабочий вариант сборки свечи из N минут: `open` первой минуты, `close` последней, наибольший `high`, наименьший `low`, сумма `volume`, отсчёт от 00:00 UTC. С 2engine он не согласован.',
        'Узнать у 2engine окно для старших таймфреймов. Окон из 64 своих свечей без пропусков на 4h и 1D в архиве нет (`window_timeframes.csv`).',
        'Баланс классов зависит от срока (диаграмма ниже). На каждом таймфрейме его считать заново.',
    ])
    three = stage(3, 'Развороты на 1m', [
        'Отделить разворот от дрожания цены. В 65 минутах из 100 цена сдвигается меньше чем на 0,1% или стоит на месте.',
        'Искать развороты только внутри окна и непрерывного участка (`segments.csv`).',
        'Проверить модель на скачках из `moves_ge10pct.csv`: перед 146 из 160 уже было окно. Разворотов среди них никто не размечал.',
    ])
    four = stage(4, 'Развороты на старших таймфреймах', [
        'Примеров мало: на 1D у инструмента не больше 22 полных свечей, на 4h не больше 151. Оценки качества будут грубыми, об этом стоит написать в отчёте.',
        'Задержку считать во времени от разворота до сигнала. Отдельно записывать, насколько окно отставало от текущего времени.',
    ])
    five = stage(5, 'Общий сигнал и сервис', [
        'На входе проверять версию контракта, 64 строки и порядок шести полей.',
        'При `WARMUP` сигнал не выдавать. Тестами покрыть четыре причины `WARMUP`, ответ с `readyOnly=true` и инструмент, которого не было в обучении.',
        'Сравнивать `windowEndTimestamp` с текущим временем. Считать сигнал только по закрытым минутам.',
        'Для общего сигнала по рынку учесть часы, когда окна нет ни у одного инструмента (`window_outages.csv`).',
    ])
    return f'''
<h1>Как использовать это на каждом этапе</h1>
{P('Минутную модель можно начинать на этом архиве, как только согласована разметка. Ниже рекомендации EDA по этапам. Решения о классах, признаках и метриках принимают те, кто делает этап.', 'wide2')}
<div class="stagecols"><div>{one}{two}</div><div>{three}{four}{five}</div></div>
<h3 class="sub">Что стало с ценой через заданное время</h3>
<div class="fig">{fig_horizons()}
<div class="cap">{md('Цена закрытия сравнивается с ценой ровно через срок у строк с окном из 64 минут (`window_horizons.csv`). Срок идёт от каждой минуты, свечи старших таймфреймов не строились. Таким был бы баланс классов при метке по знаку изменения.')}</div></div>'''


def questions_page():
    questions = [
        ('Что считать направлением?', 'Движение за следующую минуту, за несколько минут вперёд или идущий сейчас тренд. Ещё нужно решить, что отвечать при неизменной цене и нужен ли общий сигнал по рынку.',
         'От ответа зависит разметка первого этапа. Пока его нет, у одной и той же строки может быть несколько правильных ответов.'),
        ('Что считать разворотом и какая задержка допустима?', '',
         'Без этого нельзя разметить развороты и посчитать метрики этапов 3 и 4. Чем дольше модель ждёт подтверждения, тем меньше ложных сигналов и тем больше задержка.'),
        ('Какое окно модель получает на старших таймфреймах?', 'В ответе описано только окно 1m. Как собирать старшие свечи и их `rd_value`, тоже не сказано.',
         'Если на 4h и 1D окно тоже состоит из 64 своих свечей без пропусков, в архиве таких окон нет. Тогда для этапов 2 и 4 нужна другая схема или более длинная история.'),
        ('Что сервис должен вернуть?', 'Нужны формат ответа и срок, за который он должен прийти. Обновляется ли окно каждую минуту?',
         'Вход сервиса теперь известен, выход нет. Без него не написать интеграционные тесты пятого этапа.'),
        ('Совпадает ли `rd_value` в CSV и в API и как оно считается?', 'Для сверки нужен суточный CSV за день, когда сняты ответы API.',
         'Пока совпадение не доказано, качество модели с `rd_value` на истории может не подтвердиться в работе.'),
        ('На каком периоде пройдёт итоговая проверка?', 'Будет ли история, где рынок растёт?',
         'Кто выделит отложенный период, не решено. В архиве один месяц, и цены в нём в основном падали. Поведение модели на росте по нему не узнать.'),
        ('Что означают метка времени и объём?', '`windowEndTimestamp` — это начало последней минуты? В чём измеряется `volume`?',
         'По данным метка времени похожа на начало минуты, подтверждения нет. От этого зависит расчёт задержки. Единицы объёма нужны, чтобы сравнивать инструменты.'),
    ]
    asked = ''.join(
        f'<tr><td class="qn"><span class="sq">{i}</span></td><td class="qq"><b>{md(q)}</b>{(" " + md(d)) if d else ""}</td>'
        f'<td class="qw">{md(w)}</td></tr>' for i, (q, d, w) in enumerate(questions, 1))
    contents = [
        ('01_quality_time.ipynb', 'целостность архива, формат строк, календарь, пропуски'),
        ('02_prices_volume.ipynb', 'цена и объём, нулевой объём, скачки, движения вверх и вниз'),
        ('03_time_structure.ipynb', 'рынок по дням, совместные движения, метка времени, `rd_value`'),
        ('04_model_windows.ipynb', 'окна из 64 минут подряд по ответам 2engine, старшие таймфреймы'),
        ('tables/', '38 таблиц с числами из ноутбуков'),
        ('MarketScreener_context.md', 'описание данных, ответы 2engine и примеры кода для нейросети. В файле есть значения из архива, про NDA см. страницу 5'),
        ('ms_data.py', 'загрузка архива с проверкой контрольных сумм'),
    ]
    listed = ''.join(f'<tr><td class="fn">{name}</td><td>{md(note)}</td></tr>' for name, note in contents)
    return f'''
<h1>Что осталось открытым</h1>
{P('На эти вопросы не отвечают ни данные, ни ответы 2engine. Без них не проверить модель на растущем рынке, не сверить архив с API и не собрать таймфреймы 4h и 1D.', 'wide2')}
<table class="qt"><tr class="qh"><td></td><td>Вопрос</td><td>Почему он важен</td></tr>{asked}</table>
<h1 class="h1b">Где что лежит в папке с EDA</h1>
<table class="ft">{listed}</table>'''


# ---------------------------------------------------------------- оформление
CSS = f'''
@page {{ size: 210mm 297mm; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; }}
body {{ font-family: 'Golos Text', sans-serif; color: {INK}; font-size: 9.9pt; line-height: 1.46;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; hyphens: manual; }}
.page {{ width: 210mm; height: 297mm; padding: 14mm 19mm 0 19mm; position: relative; overflow: hidden; break-after: page; }}
.foot {{ position: absolute; left: 19mm; right: 19mm; bottom: 8.5mm; display: flex; justify-content: space-between;
        font-size: 7.6pt; color: #7a808a; }}
h1 {{ font-size: 19pt; line-height: 1.12; font-weight: 800; letter-spacing: -0.012em; margin: 0 0 3.4mm; }}
h1.title {{ font-size: 28pt; line-height: 1.04; letter-spacing: -0.02em; margin: 2mm 0 3.6mm; max-width: 150mm; }}
h1.h1b {{ margin-top: 4.4mm; }}
h2 {{ font-size: 12.4pt; line-height: 1.25; font-weight: 700; margin: 0 0 2.4mm; display: flex; align-items: baseline; gap: 2.2mm; }}
h3 {{ font-size: 10.6pt; line-height: 1.3; font-weight: 700; margin: 0 0 1.8mm; }}
h3.sub {{ margin-top: 3.4mm; }}
p {{ margin: 0 0 2.2mm; }}
p.lead {{ font-size: 11pt; line-height: 1.44; max-width: 172mm; margin-bottom: 5.6mm; }}
p.wide {{ max-width: 150mm; }}
p.wide2 {{ max-width: 164mm; }}
b {{ font-weight: 700; }}
.nw {{ white-space: nowrap; }}
code {{ font-family: 'JetBrains Mono', monospace; font-size: 0.89em; letter-spacing: -0.01em; white-space: nowrap; }}
.kicker {{ display: flex; justify-content: space-between; font-size: 8.6pt; color: {GREY}; }}
.cap {{ font-size: 8.1pt; line-height: 1.4; color: {GREY}; margin-top: 1.4mm; }}
svg {{ display: block; }}
.two {{ display: grid; grid-template-columns: 105mm 60mm; column-gap: 7mm; align-items: start; }}
.req2 {{ display: grid; grid-template-columns: 1fr 1fr; column-gap: 8mm; margin-top: 3.4mm; }}
.req2 p {{ border-top: 0.33mm solid {INK}; padding-top: 2mm; margin-bottom: 0; }}
.sq {{ display: inline-flex; align-items: center; justify-content: center; width: 4.6mm; height: 4.6mm; border: 0.33mm solid {INK};
      font-size: 8.2pt; font-weight: 700; line-height: 1; flex: none; }}
ol.stages {{ list-style: none; margin: 0 0 3mm; padding: 0; }}
ol.stages li {{ display: grid; grid-template-columns: 4.6mm 1fr; column-gap: 3mm; align-items: start; padding: 0.75mm 0; max-width: 168mm; }}
ol.stages li .sq {{ margin-top: 0.35mm; }}
.fig {{ margin: 0 0 3.2mm; }}
.passport {{ display: grid; grid-template-columns: 54mm 1fr; column-gap: 7mm; align-items: start; margin: 0.6mm 0 0; }}
table {{ border-collapse: collapse; }}
table.pt td {{ padding: 0.42mm 0; vertical-align: baseline; font-size: 9.2pt; line-height: 1.35; }}
table.pt td.f {{ font-family: 'JetBrains Mono', monospace; font-size: 8.3pt; font-weight: 500; width: 27mm; }}
table.pt td.v {{ font-family: 'JetBrains Mono', monospace; font-size: 8.3pt; width: 27mm; color: {GREY}; }}
table.pt tr.ban td.f {{ text-decoration: line-through; text-decoration-thickness: 0.3mm; }}
.legend {{ display: flex; flex-wrap: wrap; column-gap: 5mm; row-gap: 0.8mm; font-size: 8.3pt; margin-top: 1.9mm; }}
.lg {{ display: inline-flex; align-items: center; gap: 1.5mm; }}
.sw {{ width: 2.6mm; height: 2.6mm; display: inline-block; }}
ol.steps {{ list-style: none; margin: 0 0 3.6mm; padding: 0; display: grid; grid-template-columns: repeat(6, 1fr); column-gap: 4mm; }}
ol.steps li {{ display: flex; flex-direction: column; font-size: 8.9pt; line-height: 1.38; border-top: 0.33mm solid {INK}; padding-top: 1.8mm; }}
ol.steps li b {{ font-size: 9.9pt; margin: 1.3mm 0 0.5mm; }}
.prob {{ margin: 0 0 5mm; }}
.prob p {{ font-size: 9.5pt; line-height: 1.43; }}
.pn {{ display: inline-flex; align-items: center; justify-content: center; width: 5.4mm; height: 5.4mm; background: {INK}; color: #fff;
      font-size: 9.6pt; font-weight: 700; line-height: 1; flex: none; position: relative; top: -0.2mm; }}
.prow {{ display: grid; grid-template-columns: 62mm 1fr; column-gap: 8mm; align-items: start; }}
.ptxt p:last-child, .cols2 p:last-child {{ margin-bottom: 0; }}
.cols2 {{ display: grid; grid-template-columns: 1fr 1fr; column-gap: 8mm; }}
.fig.tl {{ margin: 1mm 0 3mm; }}
.stagecols {{ display: grid; grid-template-columns: 1fr 1fr; column-gap: 9mm; align-items: start; margin-top: 2mm; }}
.stage {{ margin: 0 0 3.2mm; }}
.stage h3 {{ display: flex; align-items: center; gap: 2.4mm; font-size: 11pt; margin-bottom: 2.2mm; }}
.stage h3 .sq {{ background: {INK}; color: #fff; }}
ul.chk {{ list-style: none; margin: 0; padding: 0; }}
ul.chk li {{ position: relative; padding-left: 6mm; margin: 0 0 1.6mm; font-size: 9.4pt; line-height: 1.42; }}
ul.chk li::before {{ content: ''; position: absolute; left: 0; top: 0.75mm; width: 2.9mm; height: 2.9mm; border: 0.3mm solid {INK}; }}
table.qt {{ width: 100%; margin-top: 2mm; }}
table.qt td {{ vertical-align: top; padding: 2.2mm 0; border-top: 0.25mm solid {RULE}; font-size: 9.5pt; line-height: 1.42; }}
table.qt tr.qh td {{ border-top: none; font-size: 8.3pt; color: {GREY}; padding: 0 0 1.4mm; }}
table.qt td.qn {{ width: 8mm; }}
table.qt td.qq {{ width: 90mm; padding-right: 9mm; }}
table.ft td {{ vertical-align: baseline; padding: 1.1mm 0; font-size: 9.5pt; line-height: 1.42; }}
table.ft td.fn {{ font-family: 'JetBrains Mono', monospace; font-size: 8.5pt; font-weight: 500; width: 58mm; }}
.ans {{ margin: 0 0 2.8mm; }}
.ans.last {{ margin-bottom: 0; }}
.ans h2 {{ border-top: 0.33mm solid {INK}; padding-top: 1.7mm; margin-bottom: 1.8mm; }}
.ans p {{ font-size: 9.5pt; line-height: 1.43; }}
.ans > p:last-child, .ans .cols2 p, .staterow p {{ margin-bottom: 0; }}
.ans .fig {{ margin-bottom: 2.4mm; }}
.fig.strip {{ margin: 3mm 0 2.4mm; }}
.lgt {{ color: {GREY}; }}
.staterow {{ display: grid; grid-template-columns: auto 1fr; column-gap: 8mm; align-items: start; }}
table.stt {{ width: 102mm; }}
table.stt td {{ padding: 0.55mm 0; border-top: 0.25mm solid {RULE}; font-size: 9.2pt; line-height: 1.35; vertical-align: baseline; white-space: nowrap; }}
table.stt tr.qh td {{ border-top: none; font-size: 8.3pt; color: {GREY}; padding: 0 4mm 1mm 0; }}
table.stt td.st {{ font-family: 'JetBrains Mono', monospace; font-size: 8.3pt; font-weight: 500; padding-right: 4mm; white-space: nowrap; }}
.shorts {{ row-gap: 2mm; }}
'''
# Наборы знаков совпадают с нарезкой файлов в report/fonts.
RANGES = {'latin': 'U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,'
                   'U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD',
          'cyrillic': 'U+0301,U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116'}
FONTS = [('Golos Text', 'golos-text', (400, 500, 600, 700, 800)), ('JetBrains Mono', 'jetbrains-mono', (400, 500))]


def font_css():
    """Шрифты встраиваются в страницу, чтобы она печаталась одинаково на любом компьютере."""
    rules = []
    for family, stem, weights in FONTS:
        for weight in weights:
            for subset, chars in RANGES.items():
                data = base64.b64encode((here / 'fonts' / f'{stem}-{subset}-{weight}-normal.woff2').read_bytes()).decode()
                rules.append(f"@font-face {{ font-family: '{family}'; font-style: normal; font-weight: {weight}; "
                             f"font-display: block; src: url(data:font/woff2;base64,{data}) format('woff2'); "
                             f"unicode-range: {chars}; }}")
    return '\n'.join(rules)


def build_html():
    pages = [first_page(), second_page(), third_page(), fourth_page(), answers_page(), stages_page(), questions_page()]
    assert len(pages) == PAGES
    body = ''.join(page(i, p) for i, p in enumerate(pages, 1))
    return (f'<!doctype html><html lang="ru"><head><meta charset="utf-8">\n'
            f'<title>Справка по данным MarketScreener, версия {VERSION}</title>\n'
            f'<style>{font_css()}\n{CSS}</style></head><body>\n{body}\n</body></html>')


# ---------------------------------------------------------------- печать в PDF
def browsers():
    """Пути к Chrome, Edge, Chromium и Brave. Переменная MS_BROWSER задаёт свой путь."""
    if os.getenv('MS_BROWSER'):
        yield os.environ['MS_BROWSER']
    for name in ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'chrome',
                 'microsoft-edge', 'microsoft-edge-stable', 'msedge', 'brave-browser'):
        found = shutil.which(name)
        if found:
            yield found
    for app in ('Google Chrome', 'Microsoft Edge', 'Chromium', 'Brave Browser'):
        yield f'/Applications/{app}.app/Contents/MacOS/{app}'
    for base in (os.getenv('PROGRAMFILES'), os.getenv('PROGRAMFILES(X86)'), os.getenv('LOCALAPPDATA')):
        for tail in ('Google/Chrome/Application/chrome.exe', 'Microsoft/Edge/Application/msedge.exe',
                     'Chromium/Application/chrome.exe', 'BraveSoftware/Brave-Browser/Application/brave.exe'):
            if base:
                yield str(Path(base) / tail)


def print_pdf():
    """Печатает report/brief.html в PDF первым подходящим браузером. Возвращает его путь или None."""
    for exe in browsers():
        if not Path(exe).exists():
            continue
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            draft = Path(temp) / 'brief.pdf'
            command = [exe, '--headless=new', '--disable-gpu', '--no-first-run', '--disable-extensions',
                       '--disable-background-networking', '--disable-component-update', '--disable-sync',
                       f'--user-data-dir={Path(temp) / "profile"}', '--no-pdf-header-footer',
                       '--print-to-pdf-no-header', '--virtual-time-budget=10000', f'--print-to-pdf={draft}',
                       htmlpath.as_uri()]
            if hasattr(os, 'geteuid') and os.geteuid() == 0:
                command.insert(1, '--no-sandbox')
            try:
                subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if draft.exists() and len(re.findall(rb'/Type\s*/Page\b', draft.read_bytes())) == PAGES:
                shutil.copyfile(draft, pdfpath)
                return exe
    return None


if __name__ == '__main__':
    verified = verify_examples()
    htmlpath.write_text(build_html(), encoding='utf-8')
    print('Примеры сверены с исходными CSV.' if verified else 'Архив с исходными CSV не найден, примеры не сверялись.')
    browser = print_pdf()
    if browser is None:
        sys.exit('Браузер для печати не найден. Откройте report/brief.html в Chrome или Edge, выберите «Печать» '
                 'и сохраните страницу как MarketScreener_brief.pdf. Путь к браузеру можно задать '
                 'переменной окружения MS_BROWSER.')
    print(pdfpath.name)
