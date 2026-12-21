# Каузальная стабилизация состояний CNN без использования будущих прогнозов.
import numpy as np


CLASS_VALUES = (-1, 0, 1)                                                       # Порядок вероятностей CNN
MINUTE_MS = 60_000                                                              # Шаг минутных прогнозов в мс


# Проверка параметров одного способа стабилизации.
def validate_method(method, parameter):
    if method == "none":
        if parameter is not None:
            raise ValueError("No parameter for none")
    elif method == "confirm":
        if isinstance(parameter, bool) or not isinstance(parameter, (int, np.integer)) or parameter < 1:
            raise ValueError("confirm requires a positive integer")
    elif method == "ema":
        if parameter is None or not 0 < parameter <= 1:
            raise ValueError("ema requires 0 < alpha <= 1")
    elif method == "hysteresis":
        if parameter is None or not 0 <= parameter <= 1:
            raise ValueError("hysteresis requires 0 <= margin <= 1")
    else:
        raise ValueError(f"Unknown method: {method}")


# Стабилизатор одного инструмента. В потоке создается отдельно для каждого symbol.
# Хранит только состояние, накопленное до текущего момента.
class StateStabilizer:
    def __init__(self, method="none", parameter=None):
        validate_method(method, parameter)
        self.method = method                                                    # Выбранный способ обработки
        self.parameter = parameter                                              # Число подтверждений, alpha или порог
        self.reset()

    # Сброс при начале потока, разрыве или недоступном прогнозе.
    def reset(self):
        self.last_timestamp = None                                              # Последняя обработанная минута
        self.current = None                                                     # Текущий индекс выходного класса
        self.pending = None                                                     # Кандидат на смену состояния
        self.count = 0                                                          # Число подряд полученных подтверждений
        self.ema = None                                                         # Накопленные вероятности EMA

    # Внутренний шаг с заранее проверенными вероятностями и индексом argmax.
    # Результат - индекс класса 0, 1 или 2.
    def _step(self, p, winner):
        if self.current is None:
            self.current = winner                                               # Первый прогноз сегмента без задержки
            if self.method == "ema":
                self.ema = (float(p[0]), float(p[1]), float(p[2]))
            return self.current

        if self.method == "none":
            self.current = winner
        elif self.method == "confirm":
            # Для смены нужны K последовательных одинаковых новых argmax.
            if winner == self.current:
                self.pending, self.count = None, 0
            else:
                if winner == self.pending:
                    self.count += 1
                else:
                    self.pending, self.count = winner, 1
                if self.count >= self.parameter:
                    self.current = winner
                    self.pending, self.count = None, 0

        elif self.method == "ema":
            alpha = self.parameter                                              # Вес текущих вероятностей
            beta = 1 - alpha                                                    # Вес прошлого сглаженного вектора
            a, b, c = self.ema                                                   # Вероятности трех классов на прошлом шаге
            a = alpha * float(p[0]) + beta * a
            b = alpha * float(p[1]) + beta * b
            c = alpha * float(p[2]) + beta * c
            self.ema = (a, b, c)                                                # EMA_t = alpha*p_t + (1-alpha)*EMA_(t-1)
            # При равенстве выбирается меньший индекс, как в np.argmax.
            idx = 1 if b > a else 0
            self.current = 2 if c > (b if idx else a) else idx

        elif self.method == "hysteresis":
            # Смена только при преимуществе нового класса над текущим не менее порога.
            if winner != self.current and float(p[winner]) - float(p[self.current]) >= self.parameter:
                self.current = winner

        return self.current

    # Потоковый вызов: один прогноз с вероятностями в порядке [-1, 0, 1].
    # Результат - исходное значение класса -1, 0 или 1.
    def update(self, timestamp, probabilities):
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, np.integer)):
            raise ValueError("Timestamp must be integer milliseconds")
        timestamp = int(timestamp)
        if timestamp % MINUTE_MS != 0:
            raise ValueError("Timestamp is outside minute grid")

        p = np.asarray(probabilities, dtype=np.float64)                         # Вектор трех вероятностей CNN
        if (p.shape != (3,) or not np.isfinite(p).all() or np.any(p < 0)
                or not np.isclose(p.sum(), 1.0, atol=1e-5)):
            raise ValueError("Invalid probabilities")
        if self.last_timestamp is not None:
            delta = timestamp - self.last_timestamp                             # Время от предыдущего прогноза
            if delta <= 0:
                raise ValueError("Expected increasing timestamps")
            if delta != MINUTE_MS:
                self.reset()                                                    # Не переносить состояние через разрыв
        self.last_timestamp = timestamp
        return CLASS_VALUES[self._step(p, int(p.argmax()))]


# Пакетное воспроизведение той же каузальной обработки для исторической оценки.
# Возвращает индексы классов (0, 1, 2), а не новые вероятности.
def stabilize_series(probabilities, timestamps, method="none", parameter=None):
    validate_method(method, parameter)
    probs = np.asarray(probabilities)                                           # Матрица (N, 3)
    ts = np.asarray(timestamps)                                                 # Время последней входной свечи, мс
    if (ts.ndim != 1 or not np.issubdtype(ts.dtype, np.integer)
            or np.any(ts % MINUTE_MS != 0) or np.any(np.diff(ts) <= 0)):
        raise ValueError("Invalid minute timestamps")
    if (probs.shape != (len(ts), 3) or not np.isfinite(probs).all()
            or np.any(probs < 0) or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)):
        raise ValueError("Invalid probability matrix")
    winners = probs.argmax(axis=1).astype(np.uint8)                             # Исходные индексы классов
    if method == "none" or not len(ts):
        return winners

    result = np.empty(len(ts), dtype=np.uint8)                                  # Выходные метки после обработки
    cuts = np.flatnonzero(np.diff(ts) != MINUTE_MS) + 1                           # Границы разрывов прогнозов
    bounds = np.r_[0, cuts, len(ts)]
    stabilizer = StateStabilizer(method, parameter)
    for a, b in zip(bounds[:-1], bounds[1:]):
        stabilizer.reset()                                                      # Отдельная история каждого сегмента
        for i in range(a, b):
            result[i] = stabilizer._step(probs[i], int(winners[i]))
    return result


# Управление независимыми состояниями инструментов при потоковых запросах.
class StreamPostprocessor:
    def __init__(self, method="none", parameter=None):
        validate_method(method, parameter)
        self.method = method                                                    # Метод стабилизации
        self.parameter = parameter                                              # Параметр метода
        self.states = {}                                                        # symbol -> (стабилизатор, вероятности, класс)

    # Сброс истории одного инструмента или всех инструментов.
    def reset(self, symbol=None):
        if symbol is None:
            self.states.clear()
        else:
            self.states.pop(str(symbol), None)

    def export_state(self, symbol):
        previous = self.states.get(str(symbol))
        if previous is None:
            return None
        stabilizer, probabilities, label = previous
        return {"method": self.method, "parameter": self.parameter,
                "last_timestamp": stabilizer.last_timestamp, "current": stabilizer.current,
                "pending": stabilizer.pending, "count": stabilizer.count,
                "ema": list(stabilizer.ema) if stabilizer.ema is not None else None,
                "probabilities": probabilities.tolist(), "label": label}

    def restore_state(self, symbol, saved):
        symbol = str(symbol)
        if saved is None:
            self.reset(symbol)
            return
        if saved.get("method") != self.method or saved.get("parameter") != self.parameter:
            raise ValueError("Postprocessing state configuration mismatch")
        timestamp, current = saved["last_timestamp"], saved["current"]
        pending, count = saved["pending"], saved["count"]
        p = np.asarray(saved["probabilities"], dtype=np.float64)
        if (type(timestamp) is not int or timestamp % MINUTE_MS or
                type(current) is not int or current not in (0, 1, 2) or
                (pending is not None and (type(pending) is not int or pending not in (0, 1, 2))) or
                type(count) is not int or count < 0 or saved["label"] != CLASS_VALUES[current] or
                p.shape != (3,) or not np.isfinite(p).all() or np.any(p < 0) or
                not np.isclose(p.sum(), 1., atol=1e-5)):
            raise ValueError("Invalid postprocessing state")
        ema = saved["ema"]
        if self.method == "ema":
            values = np.asarray(ema, dtype=np.float64)
            if (values.shape != (3,) or not np.isfinite(values).all() or
                    np.any(values < 0) or not np.isclose(values.sum(), 1., atol=1e-5)):
                raise ValueError("Invalid EMA state")
            ema = tuple(float(v) for v in values)
        elif ema is not None:
            raise ValueError("Unexpected EMA state")
        stabilizer = StateStabilizer(self.method, self.parameter)
        stabilizer.last_timestamp, stabilizer.current = timestamp, current
        stabilizer.pending, stabilizer.count, stabilizer.ema = pending, count, ema
        self.states[symbol] = (stabilizer, p.copy(), saved["label"])

    # Новый прогноз одного инструмента; повторный запрос не продвигает состояние.
    def update(self, symbol, timestamp, probabilities):
        symbol = str(symbol)
        if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, np.integer))
                or timestamp % MINUTE_MS != 0):
            raise ValueError("Invalid minute timestamp")
        timestamp = int(timestamp)
        p = np.asarray(probabilities, dtype=np.float64)                          # Исходные вероятности CNN
        if self.method == "none":
            # Без постобработки результат не зависит от истории запросов.
            return StateStabilizer().update(timestamp, p)

        previous = self.states.get(symbol)                                      # Состояние последнего принятого прогноза
        if previous is not None:
            stabilizer, last_p, label = previous
            if timestamp == stabilizer.last_timestamp:
                # Повтор того же прогноза не должен обновлять EMA или счетчик.
                if not np.array_equal(p, last_p):
                    raise ValueError("Different probabilities for the same minute; reset and replay")
                return label
            if timestamp < stabilizer.last_timestamp:
                raise ValueError("Out-of-order prediction; reset and replay")
        else:
            stabilizer = StateStabilizer(self.method, self.parameter)

        # StateStabilizer самостоятельно сбрасывается при разрыве минутной сетки.
        label = stabilizer.update(timestamp, p)
        self.states[symbol] = (stabilizer, p.copy(), label)                       # Сохранение принятого прогноза
        return label
