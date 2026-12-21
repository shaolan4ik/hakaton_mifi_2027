"""The runnable fixture path must deliver predictions without live credentials."""
import json
import os
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import threading
import time
from tempfile import TemporaryDirectory
import unittest

from filelock import FileLock

from test_marketscreener_adapter import envelope, item


ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def command(self, *arguments, credentials=None):
        env = os.environ.copy()
        env.pop("MS_API_USERNAME", None)
        env.pop("MS_API_PASSWORD", None)
        if credentials:
            env.update(MS_API_USERNAME=credentials[0], MS_API_PASSWORD=credentials[1])
        return subprocess.run([sys.executable, "-X", "utf8", "-B", "-m", "src.service.worker", "--config", "configs/marketscreener.json", *map(str, arguments)],
                              cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")

    def test_shipped_fixtures_replay_to_receiver_and_repeat_without_duplicates(self):
        with TemporaryDirectory() as temp:
            database, output = Path(temp) / "state.sqlite3", Path(temp) / "results.json"
            arguments = ["--replay", "--fixture", "fixtures/marketscreener/response_001.json",
                         "--fixture", "fixtures/marketscreener/response_002.json",
                         "--db", database, "--output", output]
            result = self.command(*arguments)
            self.assertEqual(result.returncode, 0, result.stderr)
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["predictions"]), 57)
            self.assertEqual(saved["summary"]["predictions"], 57)
            self.assertEqual(sum(p["modelName"] == "LightGBM" for p in saved["predictions"]), 13)
            self.assertEqual({p["mode"] for p in saved["predictions"]}, {"replay"})
            river = next(s for s in saved["summary"]["statuses"]
                         if s["symbol"] == "RIVER" and s["modelName"] == "cnn65")
            self.assertEqual((river["status"], river["pointsCollected"]), ("WARMUP", 66))
            repeated = self.command(*arguments)
            self.assertEqual(repeated.returncode, 0, repeated.stderr)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["summary"]["predictions"], 57)

    def test_live_run_without_credentials_exits_with_actionable_error(self):
        with TemporaryDirectory() as temp:
            result = self.command("--once", "--db", Path(temp) / "live.sqlite3")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("MS_API_USERNAME", result.stderr)

    def test_historical_fixture_requires_explicit_replay_mode(self):
        result = self.command("--fixture", "fixtures/marketscreener/response_001.json")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--replay", result.stderr)

    def test_live_get_to_real_model_and_local_receiver(self):
        received = []
        statuses = [200]
        now = time.time_ns() // 1_000_000
        end = now // 60_000 * 60_000 - 60_000
        payload = envelope([item(start=end - 63 * 60_000)])
        payload["generatedAt"] = datetime.fromtimestamp(now / 1000, timezone.utc).isoformat()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                received.append(self.path)
                self.send_response(statuses.pop(0) if len(statuses) > 1 else statuses[0])
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with TemporaryDirectory() as temp:
            config = json.loads((ROOT / "configs/marketscreener.json").read_text(encoding="utf-8"))
            config["api_url"] = f"http://127.0.0.1:{server.server_port}/api/ml/ds/feature-windows"
            config_path = Path(temp) / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output = Path(temp) / "result.json"
            result = self.command("--once", "--config", config_path,
                                  "--db", Path(temp) / "live.sqlite3", "--output", output,
                                  credentials=("test-student", "test-password"))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(received), 1)
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved["predictions"][0]["status"], "READY")
            self.assertEqual(saved["predictions"][0]["mode"], "live")
            self.assertEqual(saved["predictions"][0]["windowEndTimestamp"], end)
            self.assertNotIn("test-password", result.stdout + result.stderr + output.read_text(encoding="utf-8"))
            statuses[:] = [200, 401]
            rejected = self.command("--poll-seconds", "1", "--config", config_path,
                                    "--db", Path(temp) / "live.sqlite3", "--output", output,
                                    credentials=("test-student", "test-password"))
            self.assertEqual(rejected.returncode, 2)
            failed_snapshot = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(failed_snapshot["results"], [])
            self.assertFalse(failed_snapshot["summary"]["health"]["sourceReachable"])
            self.assertNotIn('"direction"', rejected.stdout)

    def test_second_writer_is_rejected_before_touching_state(self):
        with TemporaryDirectory() as temp:
            database, output = Path(temp) / "state.sqlite3", Path(temp) / "output.json"
            with FileLock(str(database) + ".worker.lock"):
                result = self.command("--replay", "--fixture", "fixtures/marketscreener/response_001.json",
                                      "--db", database, "--output", output)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(database.exists())


if __name__ == "__main__":
    unittest.main()
