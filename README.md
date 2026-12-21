# MarketScreener

EDA лежит в папке [EDA](EDA/).

Проект определяет направление рынка по 64 закрытым минутным свечам. Классы LightGBM — `-1` (SELL_HOLD), `0` (NEUTRAL) и `1` (BUY_HOLD). В Streamlit можно посмотреть цену и предсказания. CNN65 использовали для сравнения моделей.

## Установка

Нужен Python 3.12. Все команды запускаются из папки проекта.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

**Linux и macOS**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

## Тестовый инференс без доступа к API

После установки зависимостей выполните из корня проекта:

```sh
python -m src.service.worker --config configs/marketscreener-trained.json --replay --fixture fixtures/marketscreener/response_001.json --fixture fixtures/marketscreener/response_002.json --db runtime/readme-replay.sqlite3 --output runtime/readme-replay.json
```

Используются сохранённые ответы API и поставленный комплект LightGBM;
логин, пароль и большой датасет не нужны. Время обработки берётся из fixtures.
Результаты записываются в отдельные SQLite-базу и JSON-файл. Для поставленных
весов ожидаются 13 уникальных прогнозов. Повтор той же команды с той же базой
не должен увеличивать их число: обработанные окна получают статус `DUPLICATE`.

Готовый результат содержит `schemaVersion: direction-result-v1`, `status: READY`,
`direction` в {-1, 0, 1}, `confidence`, три вероятности классов, инструмент,
таймфрейм, версию модели и время окна. Для WARMUP, STALE и ERROR направление
не выдаётся. Этот запуск проверяет работу сервиса, а не качество модели.

## Подключение к рабочему API

Сервис загружает веса из `deployment/lightgbm/lgb_12_final.txt`. Streamlit показывает предсказания, которые сервис сохраняет в SQLite.

Запустите сервис в первом терминале и введите логин и пароль от API. Сервис запрашивает данные раз в минуту. Во втором терминале запустите Streamlit.

**Windows**

```powershell
# Первый терминал
.\deployment\Run-MarketScreener.cmd

# Второй терминал
.\deployment\Show-Charts.cmd
```

**Linux и macOS**

```sh
# Первый терминал
sh deployment/Run-MarketScreener.sh

# Второй терминал
sh deployment/Show-Charts.sh
```

Откройте http://127.0.0.1:8502.

## Как обучить модель

Исходный архив `marketscreener-2026-10-v1` передаётся организатором отдельно
по согласованному каналу; в репозиторий большие данные не включены. До проверки
обучения и оценки передайте проверяющему архив и доступ к нему. Учётные данные
live-API для работы с архивом не требуются. Состав и контрольные суммы исходных
файлов описаны в [манифесте данных](manifests/dataset-manifest.json).

Распакуйте датасет в `data/marketscreener-2026-10-v1`. Пример пути до CSV — `data/marketscreener-2026-10-v1/raw/marketscreener/2026-10-01/0G.csv`.

```sh
python -m src.data.prepare_dataset
python -m src.models.trainLightGBM --export --export-dir artifacts/gbm/inference
```

Первая команда готовит временные splits, метки и объединённые таблицы в `data/processed/ready`. Вторая обучает LightGBM на CPU, использует validation для ранней остановки и экспортирует новый комплект в `artifacts/gbm/inference`. Метрики validation и описание запуска сохраняются в `artifacts/gbm_train/metrics.json` и `artifacts/gbm_train/generation-report.json`. Чтобы запустить сервис с новыми весами, замените комплект в `deployment/lightgbm` целиком и перезапустите сервис.

Перед повторным обучением переименуйте существующие папки `data/processed`, `artifacts/gbm_train` и `artifacts/gbm/inference`.

## Разметка и временное разделение

Используется Variant E: H=10 минут, индивидуальный train-квантиль q=0.55,
выходной порог равен 0.4 входного. Параметры заданы в
[configs/variant_e.json](configs/variant_e.json), реализация —
[generate_variant_e.py](src/labels/generate_variant_e.py). Метка строки t
доступна после закрытия свечи t+10, то есть через 11 минут от timestamp t.
При неполном будущем горизонте или разрыве метка отсутствует; цены не заполняются.
`signal_barrier` исключён из расчёта меток, признаков и отбора строк.

Интервалы UTC, правая граница не включается:

| Выборка | Начало | Конец |
|---|---|---|
| Train | 01.10.2026 | 16.10.2026 |
| Validation | 16.10.2026 | 23.10.2026 |
| Test | 23.10.2026 | 28.10.2026 |

Данных за 16 октября нет. При отборе окон применяются purge=11 и embargo=22
минуты; настройки — [split_config.json](configs/split_config.json).
Октябрьский test ранее участвовал в предварительном выборе параметров;
его результаты не являются новой независимой оценкой. Для такой оценки
нужен новый период после фиксации разметки, признаков и модели.

## Оценка и сравнение с базовыми методами

После подготовки `data/processed/ready` выполните:

```sh
python -m src.models.compare_models --data-dir data/processed/ready --split test --output artifacts/comparison-test
python -m src.models.verify_comparison --run-dir artifacts/comparison-test
```

LightGBM, CNN65 без RD, наиболее частый train-класс и правило r10 + er_10
оцениваются на одних и тех же окнах. Отчёты включают precision/recall/F1
по классам, матрицы ошибок, длительности состояний, ложные и пропущенные
переключения и задержку. Задержка считается только по сопоставленным
переходам в пределах ±3 минут. Команда проверки сверяет уникальность ключей,
контрольные суммы и матрицы ошибок с выгрузкой прогнозов.

Оценка загружает комплекты, указанные в [configs/comparison.json](configs/comparison.json),
по умолчанию — из `deployment`. Для оценки новых весов сначала перенесите
экспортированный комплект LightGBM целиком либо задайте его каталог
в отдельной конфигурации и передайте её через `--config`.

Для короткой проверки вместо полного test:

```sh
python -m src.models.compare_models --data-dir data/processed/ready --output artifacts/comparison-smoke --symbols 0G 10000NEX --max-windows-per-symbol 200
python -m src.models.verify_comparison --run-dir artifacts/comparison-smoke
```

Это 400 окон двух инструментов, `scope: limited`; их метрики не заменяют
полную оценку. Выходные каталоги должны быть новыми. Исторические результаты
и их ограничения приведены в [reports/evaluation.md](reports/evaluation.md).

## Тесты и передача результата тестовому получателю

Все тесты запускаются без внешнего API и большого датасета:

```sh
python -m unittest discover -s tests -v
```

Отдельная сквозная проверка с настоящими весами LightGBM и CNN65:

```sh
python -m src.service.integration_check --output artifacts/integration/check.json
python -m unittest discover -s tests -p test_integration_contract.py -v
```

Файл `artifacts/integration/check.json` должен быть новым. Для поставленных
комплектов ожидаются `status: OK` и `passedCases: 32`. Проверяется путь
fixture → проверка окна → признаки → модель → MockReceiver, формат результата,
привязка ко времени окна, повторная обработка и диагностические отказы.
Внешние сетевые запросы в сквозной проверке запрещены. Используются
версионированный внутренний формат `direction-result-v1` и mock-получатель;
совместимость с внешним потребителем требует предоставленного организатором
контракта. Подробнее — [reports/integration.md](reports/integration.md).

## Материалы для проверки

- [EDA: ноутбуки, таблицы и справка](EDA/README.md), [HTML-отчёт](EDA/MarketScreener_EDA.html).
- [Аудит состава и качества данных](reports/data-audit.md).
- [Оценка моделей и базовых методов](reports/evaluation.md).
- [Карточка моделей](reports/model-card.md).
- [Сквозная интеграционная проверка](reports/integration.md).
- [Манифест данных](manifests/dataset-manifest.json), [определение разметки](manifests/label-definition.json), [схема признаков](manifests/feature-schema.json), [манифест моделей](manifests/model-manifest.json).
- [Подготовка внешних данных](RUN-EXTERNAL-DATA.md), [исследовательские ноутбуки](NOTEBOOKS-START.md).

Сохранённые исторические отчёты относятся к указанным в них весам и данным.
После переобучения создавайте отдельные отчёты и сохраняйте новый комплект
вместе с его конфигурацией, признаками и контрольными суммами.
