# Запуск скриптов MarketScreener

Команды запускаются из корня `MarketScreener-submission`. Нужен Python 3.12 с зависимостями из `requirements.txt`. Установка описана в [основном README](../README.md). В примерах `python` — интерпретатор активированного окружения.

Для подготовки и оценки нужны исходные CSV. Раскладка описана в [инструкции по данным](../RUN-EXTERNAL-DATA.md). Для рабочего сервиса нужны комплект `deployment/lightgbm` и доступ к API. Для проверки на сохранённых ответах достаточно `fixtures` и готовых комплектов моделей.

Если команда создаёт каталог результатов и он уже существует, укажите новый путь. У команд с аргументами можно посмотреть справку через `--help`.

## Данные и разметка

### `data/prepare_dataset.py`

Основной способ подготовить данные. Делит свечи по времени, проверяет разбиение, строит метки Variant E и объединяет их со свечами. По умолчанию создаёт `data/processed/splits`, `data/processed/labels`, `data/processed/ready` и конфигурацию CNN65 `data/processed/configs/cnn65.json`.

```sh
python -m src.data.prepare_dataset
python -m src.data.prepare_dataset --input path/to/dataset --output artifacts/prepared
```

`--input` принимает корень распакованного датасета или каталог с дневными папками `YYYY-MM-DD`. `--compare-reference` позволяет сверить метки с совместимым эталоном, где есть `train`, `val`, `test` и `deadband-by-symbol.csv`. Если задан свой `--output`, при обучении укажите созданную папку `ready`.

### Отдельные этапы

Эти команды нужны, когда отдельный этап выполняется вручную. Для обычной подготовки достаточно `prepare_dataset.py`.

| Файл | Команда | Вход и результат |
|---|---|---|
| `data/split_dataset.py` | `python -m src.data.split_dataset` | Читает пути и даты из `configs/split_config.json`. Объединяет дневные CSV по инструменту внутри `train`, `val` и `test`. Выход по умолчанию `data/processed/splits`. |
| `data/verify_split.py` | `python -m src.data.verify_split` | По той же конфигурации сверяет разделённые свечи с исходными CSV. Записывает `data/processed/split-verification.json`. |
| `data/package_splits.py` | `python -m src.data.package_splits` | После `verify_split` собирает три ZIP и `split-manifest.json` в `data/processed/archives/split-v1`. |
| `data/split_labels.py` | `python -m src.data.split_labels` | Берёт исследовательский выход ноутбука из `artifacts/research-labels`. Нужны `symbol=*.csv.gz`, `label-definition.json` и `deadband-by-symbol.csv`, а также готовые свечи из `split_dataset`. Записывает размеченные выборки в `data/processed/labels`. |

**`labels/generate_variant_e.py`** рассчитывает пороги на train и записывает файлы с метками по выборкам, `label-definition.json`, `deadband-by-symbol.csv` и `generation-report.json`.

```sh
python -m src.labels.generate_variant_e --input data/processed/splits
python -m src.labels.generate_variant_e --input data/processed/splits --output artifacts/labels-0g --config configs/variant_e.json --symbols 0G
```

Выход по умолчанию `artifacts/generated-labels`. `--symbols` принимает несколько инструментов. Для сверки с ранее подготовленными файлами добавьте `--compare-reference PATH_TO_REFERENCE`.

**`data/expand_variant_e.py`** объединяет подготовленные метки Variant E со всеми исходными свечами. Нужны разделённые свечи и каталог меток с `label-split-manifest.json`.

```sh
python -m src.data.expand_variant_e
python -m src.data.expand_variant_e --labels-dir data/processed/labels --raw-dir data/processed/splits --output-dir artifacts/expanded-ready
```

По умолчанию результат записывается в `data/processed/ready`. Если `--raw-dir` не задан, путь берётся из `configs/split_config.json`.

**`data/datasetCNN.py`** показывает статистику окон train и val и печатает первое окно. Подготовьте `data/processed/ready` перед запуском.

```sh
python -m src.data.datasetCNN --config configs/cnn65_config_relative.json
python -m src.data.datasetCNN --config configs/cnn65_config_relative.json --max-symbols 3
```

**`data/verify_combinedCNN.py`** сравнивает старую и расширенную выборки CNN для train и val. Нужны прежний Python-модуль `DatasetCNN` и архивы старых меток и свечей. Эти входы лежат отдельно от сдаваемого комплекта.

```sh
python -m src.data.verify_combinedCNN --config configs/cnn_config.json --legacy-module PATH_TO_OLD_DATASET_MODULE --legacy-labels PATH_TO_OLD_LABELS --legacy-raw PATH_TO_OLD_SPLITS
```

## Обучение и экспорт

### `models/trainLightGBM.py` и `models/export_lightgbm.py`

LightGBM обучается на `data/processed/ready` с настройками `configs/lightgbm_config.json`. Формулы признаков берутся из `notebooks/Classic_ML_descision_2.ipynb`. Результаты обучения по умолчанию попадают в `artifacts/gbm_train`.

```sh
python -m src.models.trainLightGBM
python -m src.models.trainLightGBM --export
python -m src.models.trainLightGBM --config configs/lightgbm_config.json --labels artifacts/prepared/ready --notebook notebooks/Classic_ML_descision_2.ipynb --output artifacts/gbm_train_custom --export --export-dir artifacts/gbm/inference
```

`--export` собирает комплект для инференса. Если `--export-dir` не указан, комплект появится в `artifacts/gbm/inference_repro`. Сервис использует модель из `deployment/lightgbm`. Для обновления сервиса перенесите туда весь новый комплект.

Для отдельного экспорта уже сохранённого файла весов:

```sh
python -m src.models.export_lightgbm --model deployment/lightgbm/lgb_12_final.txt --features deployment/lightgbm/FEATURE_COLS_FINAL.json --notebook notebooks/Classic_ML_descision_2.ipynb --output artifacts/gbm_export
```

Без параметров экспортёр ищет веса и список признаков в `artifacts/gbm`, а результат пишет в `artifacts/gbm/inference`. `--metrics PATH_TO_METRICS_JSON` прикладывает метрики в `evaluation.json`.

### `models/trainCNN.py`

Обучает CNN или CNN65 на подготовленных таблицах. Выбор архитектуры, признака RD и нормализации задаётся конфигом.

```sh
python -m src.models.trainCNN --config configs/cnn_config.json --device cpu --run-name cnn_cpu
python -m src.models.trainCNN --config data/processed/configs/cnn65.json --device cpu --run-name cnn65_check
python -m src.models.trainCNN --config configs/cnn65_config_relative.json --device cpu --epochs 1 --batch-size 64 --train-stride 4 --val-stride 4 --max-symbols 3 --run-name cnn65_smoke --progress-every 20
```

Первый пример использует исходную CNN, второй — CNN65 с конфигом от `prepare_dataset`, третий — короткую проверку на нескольких инструментах. `--device` принимает `cpu`, `auto`, `cuda` или `cuda:N`. Результат содержит `model.pt`, `config.json`, `normalization.json`, `metrics.json` и историю обучения в каталоге запуска внутри `artifacts`.

### `models/modelCNN.py` и `models/prepareCNN65.py`

`modelCNN.py` проверяет прямой проход, вероятности и градиенты на искусственном батче. Входной датасет и готовые веса для этой проверки не нужны.

```sh
python -m src.models.modelCNN --config configs/cnn_config.json --device cpu
python -m src.models.modelCNN --config configs/cnn65_config_relative.json --device cpu
```

`prepareCNN65.py` создаёт четыре CNN65-конфига из сохранённых настроек старых запусков CNN. Опций командной строки нет.

```sh
python -m src.models.prepareCNN65
```

Скрипт ожидает четыре исходных `config.json` в каталогах `artifacts/cnn1d_v1_h1_{no_rd,rd}_{robust,relative}_e20`. Он прекращает работу, если целевые конфиги уже существуют. В текущем комплекте они лежат в `configs/`, поэтому для обычного обучения повторная генерация не требуется.

## Оценка и офлайн-инференс

### `models/compare_models.py`, `models/verify_comparison.py`, `models/notebook_rule.py`

`compare_models.py` оценивает majority, правило `r10 + er_10`, LightGBM и CNN65 на общих окнах. По умолчанию берёт test, готовые данные из `data/processed/ready` и модели из `configs/comparison.json`.

```sh
python -m src.models.compare_models
python -m src.models.compare_models --data-dir data/processed/ready --split val --config configs/comparison.json --output artifacts/comparison-val --batch-size 512 --threads 1
python -m src.models.compare_models --output artifacts/comparison-smoke --symbols 0G 10000NEX --max-windows-per-symbol 200
```

Первый вариант сохраняет прогнозы и метрики в `artifacts/comparison-test`. Третий ограничивает прогон двумя инструментами и 200 окнами на каждый.

`verify_comparison.py` проверяет готовую выгрузку, уникальность окон, допустимые классы, матрицы ошибок и контрольные суммы. С `--data-dir` также сверяет исходные файлы оценочной выборки и train-файлы калибровки правила. Записывает `export-check.json` рядом с выгрузкой.

```sh
python -m src.models.verify_comparison
python -m src.models.verify_comparison --run-dir artifacts/comparison-smoke --data-dir data/processed/ready
```

`notebook_rule.py` пересчитывает пороги базового правила по train и сверяет число окон и округлённые пороги с сохранённым экспериментом. Для обычной оценки уже есть `configs/notebook-rule-thresholds.json`.

```sh
python -m src.models.notebook_rule --data-dir data/processed/ready --output artifacts/rule-thresholds.json
```

### `models/evaluateCNN.py` и `models/evaluatePostprocessingCNN.py`

`evaluateCNN.py` загружает обученный комплект CNN/CNN65 из `--run-dir`. Внутри должны быть `config.json`, `model.pt`, `normalization.json` и `metrics.json`. Данные берутся из сохранённого конфига модели.

```sh
python -m src.models.evaluateCNN --run-dir artifacts/cnn65_check --split val --device cpu
python -m src.models.evaluateCNN --run-dir artifacts/cnn65_check --split test --device cpu --switch-tolerance-minutes 3 --confidence-threshold 0.6 --latency-repeats 200 --save-predictions --output-name evaluation_test_full --progress-every 500
```

По умолчанию внутри каталога запуска создаётся `evaluation_val` или `evaluation_test`. `--save-predictions` добавляет подробную выгрузку прогнозов. `--output-name` задаёт имя новой подпапки.

`evaluatePostprocessingCNN.py` сравнивает варианты сглаживания на validation. Требует `val_stride=1` и записывает `summary.csv` и `comparison.json` в подпапку запуска.

```sh
python -m src.models.evaluatePostprocessingCNN --run-dir artifacts/cnn65_check --device cpu
python -m src.models.evaluatePostprocessingCNN --run-dir artifacts/cnn65_check --device cpu --switch-tolerance-minutes 3 --output-name postprocessing_experiment
```

### `models/predictCNN.py`

Берёт данные конкретного инструмента из `data/processed/ready/train` или `val`. Без `--replay-windows` строит прогноз по последнему окну. При повторном проигрывании окон `--report` сохраняет отчёт в новый JSON-файл.

```sh
python -m src.models.predictCNN --run-dir deployment/cnn65/no_rd --symbol 0G --split val
python -m src.models.predictCNN --run-dir deployment/cnn65/no_rd --symbol 0G --split val --raw --replay-windows 100 --report artifacts/cnn65-replay.json
python -m src.models.predictCNN --run-dir deployment/cnn/no_rd --symbol 0G --split train --postprocessing-config configs/cnn_postprocessing_no_rd.json
```

`--raw` отключает сглаживание. Вместе с `--postprocessing-config` его использовать нельзя. Для LightGBM отдельного CLI в `predictLightGBM.py` нет. Его вызывает воркер.

## Сервис и проверка комплекта

### `service/worker.py`

По умолчанию загружает LightGBM из `deployment/lightgbm` по `configs/marketscreener-trained.json`. Для live можно ввести учётные данные через `--prompt-credentials` или задать `MS_API_USERNAME` и `MS_API_PASSWORD` в окружении.

```sh
python -m src.service.worker --prompt-credentials
python -m src.service.worker --prompt-credentials --once
python -m src.service.worker --status
python -m src.service.worker --replay --fixture fixtures/marketscreener/response_001.json --fixture fixtures/marketscreener/response_002.json
python -m src.service.worker --status --replay
```

- `--once` выполняет один цикл live-опроса. Без него воркер опрашивает API раз в минуту.
- `--replay` читает сохранённые ответы в указанном порядке без обращения к API. `--fixture` можно повторять. Прогнозы replay сохраняются в отдельную SQLite-базу.
- `--status` читает состояние существующей базы. С `--replay` используется replay-база.
- `--config` выбирает профиль, `--db` и `--output` переопределяют пути к SQLite и JSON-снимку, `--poll-seconds` меняет интервал опроса. `--require-explicit-timestamps` отключает восстановление времени отдельных свечей по границам окна.

### `service/charts.py`

Запустите воркер первым терминалом. Во втором откройте Streamlit. Конфиг и режим должны совпадать с воркером. Если путь к базе изменили через `--db`, укажите этот путь и в конфиге графиков для соответствующего режима.

```sh
python -m streamlit run src/service/charts.py --server.address 127.0.0.1 --server.port 8502
python -m streamlit run src/service/charts.py --server.address 127.0.0.1 --server.port 8502 -- --replay
python -m streamlit run src/service/charts.py --server.address 127.0.0.1 --server.port 8502 -- --config configs/marketscreener-trained.json
```

Адрес страницы `http://127.0.0.1:8502`. Параметры после `--` передаются скрипту графиков.

### `service/integration_check.py` и `service/verify_model_manifest.py`

Первый скрипт прогоняет сохранённые окна через готовые LightGBM и CNN65 и проверяет результаты тестовым получателем. Укажите новый путь для JSON-отчёта.

```sh
python -m src.service.integration_check --output artifacts/integration/check.json
```

Второй сверяет файлы моделей, схему признаков, метрики и контрольные суммы. Для полного прогона нужен отдельно сохранённый архивный каталог `reports` с исходными JSON-отчётами и выгрузкой прогнозов.

```sh
python -m src.service.verify_model_manifest --archived-reports "PATH_TO_ARCHIVED_REPORTS"
```

## Модули без самостоятельного запуска

| Модуль | Где используется |
|---|---|
| `features/normalizationCNN.py` | Обучение, оценка и инференс CNN используют нормализацию и её сохранённые параметры. |
| `models/postprocessingCNN.py` | Инференс CNN и оценка сглаживания используют последовательную обработку прогнозов. |
| `models/predictLightGBM.py` | Воркер, сравнение моделей и интеграционный тест загружают через этот модуль готовую LightGBM. |
| `service/chart_data.py` | Streamlit читает через него цены и прогнозы из SQLite. |
| `service/mock_receiver.py` | Интеграционная проверка использует тестового получателя и валидатор выходного сообщения. |
| `service/state.py` | Воркер хранит здесь свечи, прогнозы и состояние обработки через SQLite. |
| `transport/marketscreener.py` | Воркер использует клиент API и правила проверки структуры и свежести окна. |
