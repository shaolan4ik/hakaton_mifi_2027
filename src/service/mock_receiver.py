"""In-memory contract receiver for an isolated direction-state acceptance test."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import math

from src.service.state import StateConflict, encode
from src.transport.marketscreener import COLUMNS, MINUTE_MS, utc_ms


def validate_result(payload):
    """Validate the internal format; no platform signal/rating mapping is assumed."""
    if (payload.get('schemaVersion') != 'direction-result-v1'
            or payload.get('status') != 'READY' or payload.get('mode') != 'replay'
            or payload.get('timeframe') != '1m'):
        raise ValueError('Unsupported result schema, status, mode or timeframe')
    for name in ['symbol', 'modelName', 'modelVersion', 'bundleId', 'processingId']:
        if not isinstance(payload.get(name), str) or not payload[name]:
            raise ValueError('Missing result identity: ' + name)
    for name in ['windowStartTimestamp', 'windowEndTimestamp', 'windowCloseTimestamp', 'targetTimestamp']:
        if type(payload.get(name)) is not int or payload[name] < 0 or payload[name] % MINUTE_MS:
            raise ValueError('Invalid result time: ' + name)
    end = payload['windowEndTimestamp']
    if (end - payload['windowStartTimestamp'] != 63 * MINUTE_MS
            or payload['windowCloseTimestamp'] != end + MINUTE_MS
            or payload['targetTimestamp'] != end + MINUTE_MS
            or utc_ms(payload.get('generatedAt')) < payload['windowCloseTimestamp']):
        raise ValueError('Result is not aligned to the closed input window')
    direction = payload.get('direction')
    if type(direction) is not int or direction not in (-1, 0, 1):
        raise ValueError('Invalid direction class')
    if payload.get('directionName') != {-1:'SELL_HOLD', 0:'NEUTRAL', 1:'BUY_HOLD'}[direction]:
        raise ValueError('Invalid direction name')
    probabilities = payload.get('probabilities')
    if not isinstance(probabilities, dict) or set(probabilities) != {'-1', '0', '1'}:
        raise ValueError('Expected three class probabilities')
    values = [*probabilities.values(), payload.get('confidence')]
    if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError('Invalid probability or confidence')
    if (not math.isclose(sum(probabilities.values()), 1., abs_tol=1e-6)
            or not math.isclose(payload['confidence'], probabilities[str(direction)], abs_tol=1e-6)):
        raise ValueError('Probabilities or confidence are inconsistent')
    identity = f"{payload['mode']}|{payload['bundleId']}|{payload['symbol']}|1m|{end}"
    if payload['processingId'] != hashlib.sha256(identity.encode()).hexdigest():
        raise ValueError('Processing identifier does not match the window/model')
    if any(k in payload for k in ('signal', 'price', 'rating', 'source', 'turn')):
        raise ValueError('Unconfirmed platform fields must not be invented')


class MockReceiver:
    """Small transactional test double for the existing InferenceWorker interface."""
    def __init__(self):
        self.predictions = {}
        self.candles = {}
        self.statuses = {}
        self.calibrations = {}
        self.stream_states = {}

    @contextmanager
    def transaction(self):
        saved = deepcopy(self.__dict__)
        try:
            yield
        except BaseException:
            self.__dict__.clear()
            self.__dict__.update(saved)
            raise

    def load_calibrations(self, bundle_id):
        return {s:deepcopy(v) for (b,s),v in self.calibrations.items() if b == bundle_id}

    def save_calibration(self, bundle_id, symbol, stats):
        self.calibrations[bundle_id,symbol] = deepcopy(stats)

    def load_stream_states(self, bundle_id):
        return {s:deepcopy(v) for (b,s),v in self.stream_states.items() if b == bundle_id}

    def save_stream_state(self, bundle_id, symbol, state):
        if state is not None:
            self.stream_states[bundle_id,symbol] = deepcopy(state)

    def get_prediction(self, bundle_id, symbol, end):
        return deepcopy(self.predictions.get((bundle_id,symbol,end)))

    def latest_prediction_end(self, bundle_id, symbol):
        return max((e for b,s,e in self.predictions if b == bundle_id and s == symbol), default=None)

    def save_prediction(self, bundle_id, symbol, end, fingerprint, payload):
        validate_result(payload)
        if (payload['bundleId'],payload['symbol'],payload['windowEndTimestamp']) != (bundle_id,symbol,end):
            raise ValueError('Receiver key does not match payload')
        key = (bundle_id,symbol,end)
        if key in self.predictions:
            raise StateConflict('Receiver already has this model/window')
        self.predictions[key] = (fingerprint,deepcopy(payload))

    def save_status(self, bundle_id, symbol, payload):
        self.statuses[bundle_id,symbol] = deepcopy(payload)

    def ingest(self, symbol, candles, *, retain):
        history = self.candles.setdefault(symbol,{})
        for candle in candles:
            timestamp = candle['timestamp']
            if timestamp in history:
                a = encode([float(history[timestamp][k]) for k in COLUMNS])
                b = encode([float(candle[k]) for k in COLUMNS])
                if a != b:
                    raise StateConflict('Previously observed closed candle changed')
            history[timestamp] = deepcopy(candle)
        keep = sorted(history)[-retain:]
        self.candles[symbol] = {t:history[t] for t in keep}

    def contiguous_history(self, symbol, end, limit, *, require_rd=False):
        if require_rd:
            raise ValueError('This acceptance slice covers no-RD direction models')
        history = self.candles.get(symbol,{})
        result = []
        for i in range(limit):
            candle = history.get(end-i*MINUTE_MS)
            if candle is None:
                break
            result.append(deepcopy(candle))
        return result[::-1]

    @property
    def received(self):
        return [deepcopy(value[1]) for value in self.predictions.values()]
