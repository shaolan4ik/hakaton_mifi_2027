"""Read-only MarketScreener client and strict model-window-64x6-v1 adapter."""
from dataclasses import dataclass
from datetime import datetime
import math
import re
import time
from urllib.parse import urlsplit

import requests


API_URL = "https://ms.2eng.ru/api/ml/ds/feature-windows"
CONTRACT = "model-window-64x6-v1"
COLUMNS = ("rd_value", "open", "high", "low", "close", "volume")
MINUTE_MS = 60_000


class ContractError(ValueError):
    """An input cannot safely be mapped to the model's candle contract."""


class SourceError(RuntimeError):
    def __init__(self, message, *, retryable=False):
        super().__init__(message)
        self.retryable = retryable


def utc_ms(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("Timezone required")
        return int(parsed.timestamp() * 1000)
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise ContractError("Invalid generatedAt; timezone is required") from exc


def validate_envelope(payload):
    if not isinstance(payload, dict):
        raise ContractError("Response must be an object")
    expected = {"contractVersion": CONTRACT, "timeframe": "1m", "lookbackSteps": 64,
                "featureColumns": list(COLUMNS)}
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ContractError("Unsupported version, timeframe, lookback or feature order")
    utc_ms(payload.get("generatedAt"))
    if not isinstance(payload.get("items"), list):
        raise ContractError("items must be an array")
    return payload["items"]


def _timestamp(value):
    if type(value) is not int or value < 0 or value > 2**53 - 1 or value % MINUTE_MS:
        raise ContractError("Invalid minute timestamp")
    return value


@dataclass
class Window:
    symbol: str
    candles: list
    timestamp_source: str

    @property
    def end(self):
        return self.candles[-1]["timestamp"]


def decode_window(item, *, allow_inferred_timestamps=False):
    if not isinstance(item, dict):
        raise ContractError("Window must be an object")
    symbol = item.get("symbol")
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", symbol):
        raise ContractError("Invalid symbol")
    if item.get("state") != "READY":
        raise ContractError("Window is not READY")
    if item.get("pointsCollected") != 64 or item.get("expectedPoints") != 64:
        raise ContractError("READY window must contain 64 points")
    rows = item.get("features")
    if not isinstance(rows, list) or len(rows) != 64:
        raise ContractError("Expected a 64 by 6 feature matrix")
    for row in rows:
        if not isinstance(row, list) or len(row) != 6:
            raise ContractError("Expected a 64 by 6 feature matrix")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in row):
            raise ContractError("Non-finite or non-numeric feature")
        _, opening, high, low, close, volume = row
        if min(opening, high, low, close) <= 0 or volume < 0:
            raise ContractError("Prices must be positive and volume nonnegative")
        if not low <= min(opening, close) <= max(opening, close) <= high:
            raise ContractError("Inconsistent OHLC prices")

    start = _timestamp(item.get("windowStartTimestamp"))
    end = _timestamp(item.get("windowEndTimestamp"))
    if end - start != 63 * MINUTE_MS:
        raise ContractError("Window boundaries do not cover 64 consecutive minutes")
    if "timestamps" in item:
        timestamps = item["timestamps"]
        if not isinstance(timestamps, list) or len(timestamps) != 64:
            raise ContractError("Expected 64 explicit timestamps")
        timestamps = [_timestamp(t) for t in timestamps]
        source = "explicit"
    elif allow_inferred_timestamps:
        # The organizer must confirm READY guarantees a continuous closed-minute grid.
        timestamps = [start + i * MINUTE_MS for i in range(64)]
        source = "confirmed_ready_grid"
    else:
        raise ContractError("Missing row timestamps; READY continuity is not confirmed")
    if (timestamps[0] != start or timestamps[-1] != end or
            any(b - a != MINUTE_MS for a, b in zip(timestamps, timestamps[1:]))):
        raise ContractError("Gap, duplicate or boundary mismatch in timestamps")
    candles = [{"symbol": symbol, "timestamp": t, **dict(zip(COLUMNS, row))}
               for t, row in zip(timestamps, rows)]
    return Window(symbol, candles, source)


def validate_rd_provenance(item, window, now_ms):
    observations = item.get("rdProvenance")
    if not isinstance(observations, list) or len(observations) != len(window.candles):
        raise ContractError("RD model requires observation provenance for all 64 bars")
    result = []
    for candle, observed in zip(window.candles, observations):
        if not isinstance(observed, dict):
            raise ContractError("Invalid RD observation")
        available = observed.get("availableAt")
        if (observed.get("observationMode") != "observed" or
                observed.get("rdVersion") != "rd-minute-close-v1" or
                type(available) is not int or
                not candle["timestamp"] + MINUTE_MS <= available <= now_ms):
            raise ContractError("RD observation was not available at prediction time or has an unsupported version")
        result.append({"timestamp": candle["timestamp"], "availableAt": available,
                       "rdVersion": observed["rdVersion"], "observationMode": "observed"})
    return result


class APIClient:
    """GET only; bounded retries and messages that do not expose credentials."""
    def __init__(self, url=API_URL, username=None, password=None, *,
                 max_attempts=3, backoff_seconds=1., timeout=(5., 20.)):
        parsed = urlsplit(url)
        local = parsed.hostname in ("127.0.0.1", "localhost", "::1")
        if (parsed.username or parsed.password or parsed.query or parsed.fragment or
                parsed.path != "/api/ml/ds/feature-windows" or
                not (parsed.scheme == "https" or (parsed.scheme == "http" and local))):
            raise ValueError("Expected the HTTPS feature-windows endpoint without credentials or query")
        if not username or not password:
            raise ValueError("API username and password are required")
        if not 1 <= max_attempts <= 5 or not 0 <= backoff_seconds <= 30:
            raise ValueError("Invalid retry settings")
        self.url = url
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self.timeout = timeout
        self.session = requests.Session()
        self.session.auth = (username, password)

    def fetch(self):
        for attempt in range(self.max_attempts):
            delay = min(30., self.backoff_seconds * 2**attempt)
            try:
                response = self.session.get(
                    self.url, params={"contractVersion": CONTRACT, "lookbackSteps": 64,
                                      "readyOnly": "true"},
                    timeout=self.timeout, allow_redirects=False,
                )
            except requests.RequestException:
                error = SourceError("API network failure", retryable=True)
            else:
                with response:
                    status = response.status_code
                    if status == 200:
                        try:
                            payload = response.json()
                        except ValueError:
                            raise SourceError("API returned invalid JSON") from None
                        validate_envelope(payload)
                        return payload
                    retryable = status == 429 or 500 <= status <= 599
                    error = SourceError(f"API HTTP {status}", retryable=retryable)
                    if status == 429:
                        try:
                            delay = max(delay, min(30., float(response.headers.get("Retry-After", 0))))
                        except ValueError:
                            pass
            if not error.retryable or attempt + 1 == self.max_attempts:
                raise error from None
            time.sleep(delay)

    def close(self):
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
