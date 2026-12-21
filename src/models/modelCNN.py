# Архитектура CNN1D для классификации направления по последовательности минутных свечей.
import argparse
import json
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]                                     # Корень репозитория: два уровня выше папки src/models.


# Выбор устройства для обучения и инференса с поддержкой принудительного запуска на CPU.
def resolve_device(requested="auto"):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"             # CUDA при наличии, иначе CPU.

    device = torch.device(requested)                                           # Устройство PyTorch: cpu, cuda или cuda:N.
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device: {device}")

    # При явно заданной CUDA отсутствие GPU является ошибкой, а не переходом на CPU.
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index out of range: {device}")

    return device


# Сверточная сеть: два Conv1d, объединение признаков окна и классификатор трех состояний.
class CNN1D(nn.Module):

    # Создание слоев по конфигурации. При другом числе входных признаков нужны отдельные веса.
    def __init__(
        self,
        in_channels,
        window_size=64,
        conv_channels=(32, 64),
        kernel_size=5,
        hidden_size=32,
        dropout=0.1,
        num_classes=3,
    ):
        super().__init__()

        if len(conv_channels) != 2:
            raise ValueError("CNN1D requires two convolutional layers")

        # Число каналов, длина окна и размеры слоев должны быть положительными.
        c1, c2 = conv_channels                                                 # Число выходных каналов первой и второй свертки.
        if min(in_channels, window_size, c1, c2, kernel_size, hidden_size, num_classes) < 1:
            raise ValueError("Model dimensions must be positive")

        # Нечетное ядро позволяет сохранить длину окна при симметричном дополнении.
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.in_channels = in_channels                                         # Число входных признаков: 5 без RD или 6 с RD.
        self.window_size = window_size                                         # Число минутных свечей во входном окне.
        self.num_classes = num_classes                                         # Число выходных классов.

        padding = (kernel_size - 1) // 2                                       # Нулевое дополнение с каждой стороны для сохранения длины.

        # Свертки ищут локальные временные закономерности по всем входным каналам.
        # stride=1 сохраняет каждую временную позицию.
        self.conv1 = nn.Conv1d(in_channels, c1, kernel_size, padding=padding)  # (B, C, W) -> (B, c1, W).
        self.conv2 = nn.Conv1d(c1, c2, kernel_size, padding=padding)           # (B, c1, W) -> (B, c2, W).

        self.relu = nn.ReLU()                                                  # Нелинейность max(0, x) после сверточных и скрытого слоя.

        # После среднего по времени и последней позиции объединяются два вектора длины c2.
        self.fc1 = nn.Linear(2 * c2, hidden_size)                              # (B, 2 * c2) -> (B, hidden_size).
        self.dropout = nn.Dropout(p=dropout)                                   # Доля зануляемых активаций только при обучении.
        self.fc2 = nn.Linear(hidden_size, num_classes)                         # (B, hidden_size) -> (B, num_classes).

    # Прямой проход. X - батч свечей (B, C, W), B - размер батча, C - признаки, W - время.
    def forward(self, x):
        # Проверка формата DatasetCNN перед первой сверткой.
        if x.ndim != 3 or x.shape[1] != self.in_channels or x.shape[2] != self.window_size:
            raise ValueError(
                f"Expected input (B, {self.in_channels}, {self.window_size}), "
                f"got {tuple(x.shape)}"
            )

        x = self.relu(self.conv1(x))                                           # Локальные признаки первого уровня (B, c1, W).
        x = self.relu(self.conv2(x))                                           # Локальные признаки второго уровня (B, c2, W).

        mean_features = x.mean(dim=2)                                          # Среднее по W временным позициям: (B, c2).
        last_features = x[:, :, -1]                                            # Признаки последней входной позиции: (B, c2).

        # Среднее описывает все окно, последняя позиция сохраняет признаки недавних свечей.
        x = torch.cat((mean_features, last_features), dim=1)                   # Объединение по каналам: (B, 2 * c2).
        x = self.relu(self.fc1(x))                                             # Скрытый слой классификатора: (B, hidden_size).
        x = self.dropout(x)                                                    # Регуляризация скрытого слоя в режиме train.

        logits = self.fc2(x)                                                   # Ненормированные оценки классов: (B, num_classes).

        # CrossEntropyLoss принимает логиты, поэтому Softmax внутри модели не нужен.
        return logits


# Создание модели из общего cnn_config.json, без привязки к конкретному инструменту.
def build_model(config):
    p = config["model"]                                                        # Параметры архитектуры модели.
    in_channels = 5 + int(config["use_rd"])                                    # OHLCV + необязательный канал RD.
    classes = config["class_values"]                                           # Исходные метки в порядке индексов выходных классов.
    if list(classes) != [-1, 0, 1]:
        raise ValueError("Expected class_values [-1, 0, 1]")

    # Горизонт прогноза определяет метки Dataset, но не меняет архитектуру этой сети.
    return CNN1D(
        in_channels=in_channels,
        window_size=int(config["window_size"]),
        conv_channels=tuple(p["conv_channels"]),
        kernel_size=int(p["kernel_size"]),
        hidden_size=int(p["hidden_size"]),
        dropout=float(p["dropout"]),
        num_classes=len(classes),
    )


# Проверка прямого и обратного прохода, числа весов и вероятностей на искусственном батче.
def main():
    parser = argparse.ArgumentParser()                                         # Параметры проверочного запуска.
    parser.add_argument("--config", default=str(ROOT / "configs/cnn_config.json"))
    parser.add_argument("--device", default=None)                              # Переопределение устройства из конфигурации.
    args = parser.parse_args()                                                 # Аргументы командной строки.

    with Path(args.config).open(encoding="utf-8") as f:
        config = json.load(f)                                                  # Конфигурация CNN.

    # Фиксация seed для воспроизводимости проверки.
    torch.manual_seed(int(config["training"]["seed"]))
    # Режим выбора устройства.
    requested = args.device if args.device is not None else config["training"]["device"]
    device = resolve_device(requested)                                         # Фактическое устройство вычислений.

    model = build_model(config).to(device)                                     # Сеть с параметрами инициализации на выбранном устройстве.
    # Сумма числа обучаемых элементов тензоров.
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Искусственный батч из 4 окон для проверки интерфейса, не для оценки качества.
    x = torch.randn(4, model.in_channels, model.window_size, device=device, dtype=torch.float32)
    y = torch.tensor([0, 1, 2, 0], dtype=torch.long, device=device)            # Индексы целевых классов.

    model.train()                                                              # Режим обучения с активным Dropout.
    logits = model(x)                                                          # Ненормированные оценки классов для искусственного батча.
    criterion = nn.CrossEntropyLoss()                                          # Функция потерь многоклассовой классификации.
    loss = criterion(logits, y)                                                # Среднее значение -log(p истинного класса) по батчу.

    if logits.shape != (len(y), model.num_classes) or not torch.isfinite(loss).item():
        raise RuntimeError("Invalid logits or loss")

    loss.backward()                                                            # Расчет градиентов функции потерь по параметрам модели.

    # Все обучаемые параметры должны иметь конечные градиенты.
    gradients_ok = all(
        p.grad is not None and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.requires_grad
    )
    if not gradients_ok:
        raise RuntimeError("Invalid model gradients")

    model.eval()                                                               # Режим инференса: Dropout выключен.
    with torch.no_grad():                                                      # Отключение построения графа вычислений при инференсе.
        probs = torch.softmax(model(x), dim=1)                                 # Вероятности классов вдоль оси классов.
        predictions = probs.argmax(dim=1)                                      # Индекс класса с максимальной вероятностью.
        labels = torch.tensor(config["class_values"], device=device)           # Обратное соответствие индексов меткам.
        predicted_labels = labels[predictions]                                 # Исходные значения прогнозов: -1, 0 или 1.

    if not torch.isfinite(probs).all().item() or not torch.allclose(
        probs.sum(dim=1), torch.ones(len(y), device=device)
    ):
        raise RuntimeError("Invalid class probabilities")

    print("Устройство:", device)
    print("Архитектура:", model)
    print("Обучаемых параметров:", f"{param_count:,}")
    print("Вход X:", tuple(x.shape))
    print("Выход logits:", tuple(logits.shape))
    print("Loss:", round(loss.item(), 6))
    print("Градиенты:", gradients_ok)
    print("Вероятности:", probs.cpu().numpy())
    print("Метки:", predicted_labels.cpu().tolist())
    print("Проверка модели успешно завершена.")


# Проверочный запуск при выполнении модуля как программы.
if __name__ == "__main__":
    main()
