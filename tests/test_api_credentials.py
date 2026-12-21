"""Interactive credentials reach Basic Auth without being saved or logged."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from src.service.worker import main


ROOT = Path(__file__).resolve().parents[1]


class CredentialTests(unittest.TestCase):
    def test_local_prompt_supplies_basic_auth_without_storing_password(self):
        auth_headers = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                auth_headers.append(self.headers.get("Authorization"))
                payload = {"contractVersion": "model-window-64x6-v1", "timeframe": "1m",
                           "lookbackSteps": 64,
                           "featureColumns": ["rd_value", "open", "high", "low", "close", "volume"],
                           "generatedAt": datetime.now(timezone.utc).isoformat(), "items": []}
                self.send_response(200)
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
            console = io.StringIO()
            with patch.dict(os.environ, {"MS_API_USERNAME": "", "MS_API_PASSWORD": ""}), \
                    patch("builtins.input", return_value="student"), \
                    patch("getpass.getpass", return_value="local-test-password"), \
                    redirect_stdout(console), redirect_stderr(console):
                try:
                    code = main(["--prompt-credentials", "--once", "--config", str(config_path),
                                 "--db", str(Path(temp) / "live.sqlite3"), "--output", str(output)])
                except SystemExit as exc:
                    code = exc.code
                self.assertEqual(code, 0)
                self.assertEqual(os.environ["MS_API_PASSWORD"], "")
            self.assertEqual(auth_headers, ["Basic c3R1ZGVudDpsb2NhbC10ZXN0LXBhc3N3b3Jk"])
            self.assertNotIn("local-test-password", console.getvalue() + output.read_text())


if __name__ == "__main__":
    unittest.main()
