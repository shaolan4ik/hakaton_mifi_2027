# Ноутбуки для проверки

Все пути считаются от корня проекта. .env и переменные путей не нужны.
Распакуйте архив в data/marketscreener-2026-10-v1 и выполните:

```sh
python -m src.data.prepare_dataset
```

- notebooks/Classic_ML_descision_2.ipynb читает data/processed/ready,
  пишет artifacts/gbm и экспортирует пакет в artifacts/gbm/inference.
- notebooks/label_variants_comparison.ipynb читает data/marketscreener-2026-10-v1,
  пишет artifacts/research-labels. Параметры разметки зафиксированы в configs/variant_e.json.

Открывайте ноутбуки из корня проекта или его подпапок. Перед повтором переименуйте
старую папку результатов: существующие результаты не перезаписываются.
В GBM-ноутбуке есть эксперимент CatBoost с GPU. Для обучения LightGBM на CPU
используйте `src.models.trainLightGBM` по инструкции в [README.md](README.md).
Сохранённые выводы ноутбуков относятся к прежним запускам.

[Полный порядок команд](RUN-EXTERNAL-DATA.md).


Экспорт в `artifacts/gbm/inference` сохраняет результат обучения. Чтобы сервис использовал новые веса, замените комплект в `deployment/lightgbm` целиком. Команды запуска приведены в [README.md](README.md).
