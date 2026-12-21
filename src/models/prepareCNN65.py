# Создание четырех конфигураций CNN65 из настроек завершенных экспериментов CNN.
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                                      # Корень репозитория.
VARIANTS = (
    ("no_rd", "robust", "cnn65_config.json", False, "robust"),
    ("rd", "robust", "cnn65_config_rd.json", True, "robust"),
    ("no_rd", "relative", "cnn65_config_relative.json", False, "relative_robust"),
    ("rd", "relative", "cnn65_config_rd_relative.json", True, "relative_robust"),
)


# Чтение настроек реально обучавшихся CNN и подготовка отдельных конфигураций.
def prepare(root=ROOT):
    root = Path(root)
    pending = []                                                               # Новые конфигурации до проверки всех четырех вариантов.
    for rd, norm, filename, use_rd, mode in VARIANTS:
        old_name = f"cnn1d_v1_h1_{rd}_{norm}_e20"                               # Имя исходного эксперимента CNN.
        source = root / "artifacts" / old_name / "config.json"                 # Фактически использованные настройки обучения.
        output = root / "configs" / filename                                   # Отдельный файл настроек CNN65.

        if output.exists():
            raise FileExistsError(f"Config already exists: {output}")
        with source.open(encoding="utf-8-sig") as f:
            config = json.load(f)

        experiment = config.pop("experiment", {})                              # Удаление служебных параметров старого запуска.
        if experiment.get("max_symbols") is not None or experiment.get("selected_symbols") is not None:
            raise ValueError(f"Expected full dataset configuration: {source}")
        if (config["model_name"] != "cnn1d" or
                config["window_size"] != 64 or
                config["forecast_horizon"] != 1 or
                config["label_horizon"] != 10 or
                config["use_rd"] != use_rd or
                config["normalization"]["mode"] != mode):
            raise ValueError(f"Unexpected source configuration: {source}")
        if any(config[f"{split}_stride"] != 1 for split in ("train", "val", "test")):
            raise ValueError(f"Expected stride=1: {source}")

        config["model_name"] = "cnn65"                                         # Отдельное имя новых экспериментов.
        config["label_alignment"] = "target_row"                              # y = label из прогнозируемой строки.
        config["data_dir"] = "data/processed/ready"                            # Единый разделенный датасет Variant E.
        config.pop("labels_dir", None)                                         # Устаревший путь к отдельным файлам разметки.
        config["training"]["epochs"] = 20                                     # Максимум 20 эпох; patience сохраняется.
        pending.append((output, config))

    # Запись только после проверки всех исходных конфигураций.
    for output, config in pending:
        with output.open("x", encoding="utf-8") as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
            f.write("\n")
        print(f"Created: {output.relative_to(root)}")


if __name__ == "__main__":
    prepare()
