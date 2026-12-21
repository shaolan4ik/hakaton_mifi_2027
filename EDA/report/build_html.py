from pathlib import Path
import nbformat, mistune, html, re, base64
from bs4 import BeautifulSoup
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
root = Path(__file__).resolve().parents[1]
notebooks = ['01_quality_time.ipynb', '02_prices_volume.ipynb', '03_time_structure.ipynb', '04_model_windows.ipynb']
code_cells = 0
md=mistune.create_markdown(escape=False, plugins=['table'])
formatter=HtmlFormatter(nowrap=True, style='friendly')
css=formatter.get_style_defs('.source')
page=['''<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MarketScreener · Анализ минутных данных</title><style>
:root{--ink:#193858;--teal:#00766e;--line:#d6e0e6;--shade:#f0f5f7}
*{box-sizing:border-box}body{font:16px/1.58 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;margin:0;color:#223d52;background:white}
main{max-width:1040px;margin:auto;padding:26px 38px 68px}
header{padding:0 0 20px}header small{color:var(--teal);font-size:12px;letter-spacing:1.6px;font-weight:700}
h1,h2,h3{color:var(--ink);line-height:1.18;letter-spacing:-.02em}
h1{margin:12px 0 8px;font-size:clamp(32px,5vw,47px)}h2{font-size:clamp(24px,3.5vw,31px);margin:0 0 20px}
h4{color:var(--ink);font-size:18px;margin:30px 0 12px}h3{font-size:22px;margin:34px 0 14px}p,li{max-width:86ch}
a{color:var(--teal);text-decoration:none}a:hover{text-decoration:underline}
nav{display:flex;gap:22px;flex-wrap:wrap;background:white;padding:12px 0;border-block:1px solid var(--line);font-weight:600;position:sticky;top:0;z-index:2} @media(max-width:890px){nav{position:static;gap:10px}}
section{scroll-margin-top:72px;padding-top:40px}strong{color:#122f47}
section+section{border-top:1px solid var(--line);margin-top:32px}
figure{margin:26px auto}img{max-width:100%;height:auto;display:block;margin:auto}
details{border-left:2px solid #b4cdd6;background:#f5f8fa;margin:10px 0;width:100%}
summary{cursor:pointer;color:#40637a;font-size:13px;padding:7px 12px;font-weight:600}
pre,code{font-family:ui-monospace,"SFMono-Regular",Consolas,monospace}
pre{padding:10px 14px;line-height:1.5;font-size:13px;margin:0;overflow:auto}
p code,td code,li code{color:#155557;background:#eff6f5;padding:2px 4px;font-size:.9em;overflow-wrap:anywhere}
.output{font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;white-space:pre-wrap;background:#eaf5f4;color:#154c4e;margin:12px 0;padding:10px 14px}
.scroll{width:100%;overflow-x:auto;margin:15px 0 24px}
table{width:100%;border-collapse:collapse;text-align:right;font-size:13px;font-variant-numeric:tabular-nums;color:#244256}
td,th{border-bottom:1px solid #dfe8ea;padding:7px 10px;white-space:nowrap}
tbody th,td:first-child,th:first-child{text-align:left}
thead th{background:#e7eff4;color:var(--ink)}tbody tr:nth-child(even){background:#f6f9fa}
tr:hover{background:#e6f3f2!important}table:not(.dataframe) td,table:not(.dataframe) th{text-align:left;white-space:normal}
span.formula{font-family:Georgia,serif;font-size:1.1em;color:#102e45}
.back{display:block;text-align:right;font-size:14px;margin-top:28px}
@media(max-width:650px){main{padding:20px 14px}nav{gap:4px 12px;font-size:13px;position:static}
body{font-size:15px}section{scroll-margin-top:4px}h3{font-size:19px}}
@media print{nav,details,.back{display:none}section+section{break-before:page}figure,tr,.output{break-inside:avoid}
h2,h3{break-after:avoid}main{padding:0;max-width:none}body{font-size:10pt}.scroll{overflow:visible}table{font-size:7pt}td,th{white-space:normal;padding:3px;overflow-wrap:anywhere}}
''',css,'''</style></head><body><main id="top">
<header><small>2ENGINE &nbsp; / &nbsp; EDA · ВЕРСИЯ 8 &nbsp; / &nbsp; ОКТЯБРЬ 2026 &nbsp; / &nbsp; 1 МИНУТА &nbsp; / &nbsp; UTC</small>
<h1>MarketScreener</h1>
<p>Исследовательский анализ 8 184 077 свечей по 243 инструментам. За 1–27 октября подешевели 155 из 181 инструмента с одинаковыми границами и всеми доступными датами. Медиана изменения составила −17,34%. График и сравнение составов приведены в третьем ноутбуке. В четвёртом посчитаны окна модели по ответам 2engine: 64 минуты подряд есть у 98,45% строк. Чтобы посмотреть расчёт, раскройте строку «Код на Python» над результатом.</p></header>
<nav><a href="#n1">01 &nbsp; Проверка архива и времени</a><a href="#n2">02 &nbsp; Цена и объём</a><a href="#n3">03 &nbsp; Время и совместные движения</a><a href="#n4">04 &nbsp; Окна модели</a></nav>''']
labels=iter(['Число инструментов и покрытие по датам','Структура пропусков внутри CSV','Доли нулевого объёма и неизменного закрытия по инструментам','Распределение изменений цены закрытия','Цена вокруг двух крайних изменений','Сравнение дней для двух составов инструментов','Динамика цен фиксированной группы из 181 инструмента и медианы изменений по дням','Размер движений по часам UTC','Два примера одновременных движений','Изменение rd_value и цены по минутам часа','Строки без окна из 64 минут по причинам','Доля инструментов с окном из 64 минут по минутам'])
fmap={'r_t = 100(C_t / C_{t-1} - 1)':'r<sub>t</sub> = 100(C<sub>t</sub> / C<sub>t−1</sub> − 1)','r_t':'r<sub>t</sub>','|rd_t-rd_{t-1}|':'|rd<sub>t</sub> − rd<sub>t−1</sub>|'}
def formula(m):
    v=m.group(1)
    return '<span class="formula">'+fmap.get(v,v)+'</span>'
for index,f in enumerate([root/name for name in notebooks],1):
    page.append(f'<section id="n{index}">')
    b=nbformat.read(f,4)
    for c in b.cells:
        if c.cell_type=='markdown':
            s=re.sub(r'\$([^$]+)\$',formula,c.source)
            s=re.sub(r'^#', '##', s, flags=re.M)
            page.append(md(s))
        else:
            code_cells += 1
            if c.execution_count is None or any(o.output_type == 'error' for o in c.outputs):
                raise ValueError(f'Сначала выполните все ячейки {f.name} и сохраните результат.')
            page.append(f'<details><summary>Код на Python &nbsp;·&nbsp; {index:02}.{c.execution_count:02}</summary><pre class="source"><code>'+highlight(c.source,PythonLexer(),formatter)+'</code></pre></details>')
            for o in c.outputs:
                if o.output_type=='stream':
                    page.append('<pre class="output">'+html.escape(o.text.strip())+'</pre>')
                elif 'text/html' in o.data:
                    elem=BeautifulSoup(o.data['text/html'],'html.parser').find('table')
                    elem.attrs.pop('border',None)
                    page.append(str(elem))
                elif 'image/png' in o.data:
                    page.append('<figure><img alt="'+next(labels)+'" src="data:image/png;base64,'+o.data['image/png']+'"></figure>')
                else:raise Exception('unknown output')
    page.append('<a class="back" href="#top">К началу ↑</a></section>')
page.append('<details><summary>Общий код чтения и сверки CSV · ms_data.py</summary><pre class="source"><code>'+highlight((root/'ms_data.py').read_text(encoding='utf-8'),PythonLexer(),formatter)+'</code></pre></details>')
page.append('</main></body></html>')
output='\n'.join(page).replace('<table','<div class="scroll"><table').replace('</table>','</table></div>')
soup=BeautifulSoup(output,'html.parser')
assert len(soup.select('img'))==12 and len(soup.select('details'))==code_cells+1
assert len(soup.select('section'))==4 and not soup.select('script')
assert 'Users/' not in soup.get_text() and '$' not in soup.get_text()
assert len(soup.select('h2'))==4 and len(soup.select('h3'))>=27
print('tables',len(soup.select('table')),len(soup.select('img')),'plots')
(root/'MarketScreener_EDA.html').write_text(output, encoding='utf-8')

