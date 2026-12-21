"""API contract failures must never become invented candles or model signals."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.transport.marketscreener import (
    APIClient, ContractError, SourceError, decode_window, validate_envelope,
)


START = 1_797_612_240_000
COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]


def item(symbol="SOXS", start=START):
    return {
        "symbol": symbol, "state": "READY", "reason": None,
        "pointsCollected": 64, "expectedPoints": 64,
        "windowStartTimestamp": start, "windowEndTimestamp": start + 63 * 60_000,
        "features": [[float(i), 10., 11., 9., 10.5, 20.] for i in range(64)],
        "rdProvenance": [{"observationMode": "observed", "rdVersion": "rd-minute-close-v1",
                          "availableAt": start + (i + 1) * 60_000} for i in range(64)],
    }


def envelope(items=None):
    return {
        "contractVersion": "model-window-64x6-v1", "timeframe": "1m",
        "lookbackSteps": 64, "featureColumns": COLUMNS.copy(),
        "generatedAt": "2026-12-18T17:48:25.588Z",
        "items": [item()] if items is None else items,
    }


class AdapterTests(unittest.TestCase):
    def test_confirmed_ready_grid_maps_all_six_columns(self):
        value = decode_window(item(), allow_inferred_timestamps=True)
        self.assertEqual(value.candles[0]["timestamp"], START)
        self.assertEqual(value.candles[-1]["timestamp"], START + 3_780_000)
        self.assertEqual(value.candles[-1]["rd_value"], 63.)
        self.assertEqual(value.candles[-1]["close"], 10.5)
        self.assertEqual(value.timestamp_source, "confirmed_ready_grid")

    def test_no_timestamp_inference_without_confirmation(self):
        with self.assertRaises(ContractError):
            decode_window(item())

    def test_real_timestamps_take_precedence_and_detect_gaps(self):
        value = item()
        value["timestamps"] = [START + i * 60_000 for i in range(64)]
        self.assertEqual(decode_window(value).timestamp_source, "explicit")
        value["timestamps"][30] += 60_000
        with self.assertRaises(ContractError):
            decode_window(value, allow_inferred_timestamps=True)

    def test_rejects_bad_shape_prices_values_and_false_ready(self):
        mutations = [
            lambda x: x["features"].pop(),
            lambda x: x["features"][0].pop(),
            lambda x: x["features"][0].__setitem__(1, float("nan")),
            lambda x: x["features"][0].__setitem__(5, -1),
            lambda x: x["features"][0].__setitem__(2, 8),
            lambda x: x["features"][0].__setitem__(4, 0),
            lambda x: x.__setitem__("state", "WARMUP"),
            lambda x: x.__setitem__("windowEndTimestamp", START + 64 * 60_000),
            lambda x: x.__setitem__("pointsCollected", 63),
            lambda x: x.__setitem__("windowEndTimestamp", True),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutations.index(mutation)):
                value = item()
                mutation(value)
                with self.assertRaises(ContractError):
                    decode_window(value, allow_inferred_timestamps=True)

    def test_empty_response_is_valid_but_wrong_contract_is_not(self):
        self.assertEqual(validate_envelope(envelope([])), [])
        for key, bad in [("contractVersion", "v2"), ("timeframe", "5m"),
                         ("featureColumns", COLUMNS[::-1]), ("items", {})]:
            value = envelope()
            value[key] = bad
            with self.subTest(key=key), self.assertRaises(ContractError):
                validate_envelope(value)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.statuses = [200]
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                owner.calls.append((self.path, self.headers.get("Authorization")))
                status = owner.statuses.pop(0) if len(owner.statuses) > 1 else owner.statuses[0]
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(envelope([])).encode())

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/api/ml/ds/feature-windows"
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def test_get_auth_and_query_reach_source(self):
        with APIClient(self.url, "student", "not-a-real-password", backoff_seconds=0) as client:
            result = client.fetch()
        self.assertEqual(result["items"], [])
        route, auth = self.calls[0]
        self.assertIn("lookbackSteps=64", route)
        self.assertIn("readyOnly=true", route)
        self.assertEqual(auth, "Basic c3R1ZGVudDpub3QtYS1yZWFsLXBhc3N3b3Jk")

    def test_transient_error_retries_but_auth_failure_does_not(self):
        self.statuses = [503, 200]
        with APIClient(self.url, "u", "secret", backoff_seconds=0) as client:
            self.assertEqual(client.fetch()["items"], [])
            self.statuses = [401]
            with self.assertRaises(SourceError) as caught:
                client.fetch()
        self.assertEqual(len(self.calls), 3)
        self.assertNotIn("secret", str(caught.exception))
        self.assertFalse(caught.exception.retryable)

    def test_retries_are_bounded(self):
        self.statuses = [503]
        with APIClient(self.url, "u", "p", max_attempts=2, backoff_seconds=0) as client:
            with self.assertRaises(SourceError):
                client.fetch()
        self.assertEqual(len(self.calls), 2)


if __name__ == "__main__":
    unittest.main()
