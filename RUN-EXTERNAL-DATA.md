# Запуск с относительными путями

Все команды выполняются из корня проекта. Переменные окружения и .env не нужны.
Зависимости: `python -m pip install -r requirements.txt` (Python 3.12.10).
Здесь `python` — Python установленной .venv; активация среды необязательна.
На Windows можно использовать `.\.venv\Scripts\python.exe`, на macOS/Linux — `.venv/bin/python`.

## 1. Распаковать выданный датасет

```text
проект/
  data/
    marketscreener-2026-10-v1/
      raw/marketscreener/
        2026-10-01/0G.csv
        ...
```

Поддерживается и раскладка `data/marketscreener-2026-10-v1/2026-10-01/0G.csv`.
Большие CSV, производные таблицы и artifacts исключены из Git.

## 2. Подготовить таблицы без обучения

```sh
python -m src.data.prepare_dataset
```

Источник по умолчанию — data/marketscreener-2026-10-v1, результат — data/processed.
Повторять пути не нужно. Скрипт использует существующие процедуры split → E → expand;
даты, формулы меток, purge и embargo не меняются. Исходные CSV не перезаписываются.

```text
data/processed/
  splits/train,val,test/
  labels/train,val,test/
  ready/train,val,test/
  configs/cnn65.json
  configs/split_config.json
  preparation.json
  split-verification.json
```

Модели читают `ready`, где OHLCV и метки объединены. Служебная папка labels содержит
метки отдельно. В созданной CNN-конфигурации пути также относительные корню проекта.
Не меняйте раскладку внутри проекта при переносе на другой компьютер.
Существующий каталог результата отклоняется: для повторного запуска сначала
переименуйте data/processed, например в data/processed_previous.
При необходимости другой запуск задаётся относительными `--input` и `--output`;
внутри проекта output допускается под data/processed либо artifacts.

## 3. CNN65 — запускать самостоятельно

```sh
python -m src.models.trainCNN --config configs/cnn65_config_relative.json --device cpu --run-name cnn65_check
```

Данные: data/processed/ready. Результаты: artifacts/cnn65_check.
Эквивалентная созданная конфигурация: data/processed/configs/cnn65.json.

Оценка после завершения обучения:

```sh
python -m src.models.evaluateCNN --run-dir artifacts/cnn65_check --split val --device cpu
```

## 4. LightGBM

Откройте notebooks/Classic_ML_descision_2.ipynb из проекта или его подпапки.
Он сам находит корень, читает data/processed/ready и пишет artifacts/gbm.
Существующую artifacts/gbm нужно переименовать перед новым запуском.
Последняя ячейка экспортирует текущий запуск в artifacts/gbm/inference.
CatBoost настроен на CPU; полный Run All после смены backend ещё не проверен.

Отдельный экспорт уже обученных весов и выбранных признаков:

```sh
python -m src.models.export_lightgbm
```

По умолчанию используются artifacts/gbm/lgb_12_final.txt и FEATURE_COLS_FINAL.json;
результат — artifacts/gbm/inference. Если последняя ячейка уже экспортировала пакет,
повторный экспорт не нужен. Существующий пакет не перезаписывается.
Сохранённые deployment-модели автоматически не заменяются.

## 5. Исследовательский ноутбук разметки

`notebooks/label_variants_comparison.ipynb` читает тот же `data/marketscreener-2026-10-v1`.
Результаты — artifacts/research-labels. По умолчанию воспроизводятся зафиксированные
параметры configs/variant_e.json. Для моделей используйте таблицы общего скрипта
подготовки: исследовательский экспорт сам по себе не заменяет ready.

## 6. Сравнение готовых моделей

```sh
python -m src.models.compare_models --data-dir data/processed/ready --output artifacts/comparison-smoke --symbols 0G 10000NEX --max-windows-per-symbol 200
```

Команды полного сравнения приведены в [отчёте об оценке](reports/evaluation.md#повторение-и-ограничения). Обучение, полный повтор датасета и
выполнение на macOS/Linux при этих правках не запускаются. Известное расхождение
std_15 и версия 222 остаются отложены. Старые выводы ноутбуков исторические.


Сервис по умолчанию загружает LightGBM из `deployment/lightgbm`. Чтобы графики показали прогнозы после переобучения, замените комплект в этой папке целиком и перезапустите сервис. Команды запуска приведены в [README.md](README.md).
