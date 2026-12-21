"""Keep the page to two charts, including when a symbol is still warming up."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from streamlit.testing.v1 import AppTest

from src.service.state import StateStore
from test_chart_data import START, candle, prediction


def show_charts(database):
    from src.service.charts import render
    render(database)


class ChartsAppTests(unittest.TestCase):
    def test_empty_api_response_does_not_ask_to_start_an_already_running_worker(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "empty.sqlite3"
            with StateStore(path, mode="live") as store:
                store.set_health({"bundleId": "current", "running": True,
                                  "sourceReachable": True, "itemCount": 0})
            app = AppTest.from_function(show_charts, args=(str(path),), default_timeout=15).run()
            self.assertEqual(len(app.exception), 0)
            text = " ".join(element.value for element in app.markdown)
            self.assertIn("items: []", text)
            self.assertNotIn("Run-MarketScreener.cmd", text)

    def test_two_charts_and_symbol_selection_work_during_warmup(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "charts.sqlite3"
            with StateStore(path, mode="replay") as store:
                with store.transaction():
                    store.ingest("SOXS", [candle(0, 10.5), candle(1, 12.)], retain=1440)
                    river = [dict(candle(i, 10.5), symbol="RIVER") for i in range(2)]
                    store.ingest("RIVER", river, retain=1440)
                    store.save_prediction("current", "SOXS", START + 60_000, "hash",
                                          prediction(START + 60_000, 1))
                    store.save_status("current", "RIVER", {"status": "WARMUP",
                                                           "pointsCollected": 2, "expectedPoints": 1440})
                    store.save_prediction("other", "SOXS", START + 60_000, "hash",
                                          prediction(START + 60_000, -1, "other"))
                store.set_health({"bundleId": "current", "running": False,
                                  "models": [{"bundleId": "current", "label": "CNN65"},
                                             {"bundleId": "other", "label": "CNN EMA"}]})
            app = AppTest.from_function(show_charts, args=(str(path),), default_timeout=15).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.get("arrow_vega_lite_chart")), 2)
            self.assertEqual(app.selectbox[1].options, ["CNN65", "CNN EMA"])
            app.selectbox[1].select("CNN EMA").run()
            self.assertEqual(len(app.exception), 0)
            app.selectbox[0].select("RIVER").run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.get("arrow_vega_lite_chart")), 2)


if __name__ == "__main__":
    unittest.main()
