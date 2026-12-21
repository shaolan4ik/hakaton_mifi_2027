"""A plain page with API close prices and model direction predictions."""
import argparse
import json
from pathlib import Path
import sqlite3

import altair as alt
import pandas as pd
import streamlit as st

from src.service.chart_data import load_chart_data


ROOT = Path(__file__).resolve().parents[2]


def render(database):
    st.set_page_config(page_title="Два графика", layout="wide")

    @st.fragment(run_every=30)
    def draw():
        try:
            first = load_chart_data(database)
            if not first["symbols"]:
                health = first["health"]
                if health.get("running") and health.get("sourceReachable"):
                    st.write("Подключение к API работает, но сервер вернул пустой список (items: []). Ожидаем данные.")
                elif health.get("lastError"):
                    st.write("Ошибка получения данных: " + health["lastError"])
                else:
                    st.write("Данных пока нет. В другом терминале из корня проекта запусти "
                             "`python -m src.service.worker --prompt-credentials` и введи API-логин и пароль. Оставь это окно открытым.")
                return
            symbols = first["symbols"]
            index = symbols.index("SOXS") if "SOXS" in symbols else 0
            symbol = st.selectbox("Инструмент", symbols, index=index)
            periods = {"30 минут": 30, "1 час": 60, "3 часа": 180, "Вся история": None}
            period = st.radio("Период графиков", list(periods), index=1, horizontal=True)
            st.button("Обновить")  # Clicking reruns this fragment.
            data = load_chart_data(database, symbol)
        except FileNotFoundError:
            st.write("Данных пока нет. В другом терминале из корня проекта запусти "
                     "`python -m src.service.worker --prompt-credentials` и введи API-логин и пароль. Оставь это окно открытым.")
            return
        except (sqlite3.Error, ValueError, KeyError):
            st.write("Не получилось прочитать данные. Проверь, что сервис запущен.")
            return

        prices, predictions = data["prices"], data["predictions"]
        if data["mode"] == "replay":
            st.caption("Пример: сохранённые ответы API.")
        st.caption("Данные цены до " + prices["time"].iloc[-1].strftime("%d.%m.%Y %H:%M UTC"))
        start, end = prices["time"].min(), prices["time"].max()
        if not predictions.empty:
            end = max(end, predictions["time"].max())
        minutes = periods[period]
        if minutes is not None:
            start = max(start, end - pd.Timedelta(minutes=minutes - 1))
        prices = prices.loc[prices["time"].between(start, end)].copy()
        prices["time_utc"] = prices["time"].dt.strftime("%d.%m.%Y %H:%M UTC")
        if start == end:
            end += pd.Timedelta(minutes=1)
        time_axis = alt.X("time:T", title="Время (UTC)",
                          axis=alt.Axis(format="%H:%M", tickCount=10),
                          scale=alt.Scale(type="utc", domain=[start.isoformat(), end.isoformat()]))

        st.subheader("Цена из API")
        point_style = alt.OverlayMarkDef(size=12, filled=True, opacity=0.8)
        price_chart = alt.Chart(prices).mark_line(point=point_style, strokeWidth=1.2).encode(
            x=time_axis, y=alt.Y("close:Q", title="Цена закрытия", scale=alt.Scale(zero=False)),
            detail="segment:N", tooltip=[alt.Tooltip("time_utc:N", title="Время"),
                                         alt.Tooltip("close:Q", title="Цена", format=".8~g")],
        ).properties(height=280)
        st.altair_chart(price_chart, width="stretch")

        st.subheader("Предсказание модели")
        models = {model["label"]: model for model in data["models"]}
        if models:
            model_label = st.selectbox("Модель", list(models))
            selected = models[model_label]
            data = load_chart_data(database, symbol, bundle_id=selected["bundleId"])
            predictions = data["predictions"]
            if selected.get("modelName") == "LightGBM":
                st.caption("LightGBM · 12 признаков: " + ", ".join(selected.get("featureColumns", [])))
            if selected.get("useRD"):
                st.caption("Экспериментальная модель с RD.")
            if selected.get("labelAlignment") == "interval_end":
                st.caption("Прежняя CNN: целевые метки относятся к другому интервалу, чем у CNN65.")
        has_predictions = not predictions.empty
        predictions = predictions.loc[predictions["time"].between(start, end)].copy()
        predictions["time_utc"] = predictions["time"].dt.strftime("%d.%m.%Y %H:%M UTC")
        prediction_chart = alt.Chart(predictions).mark_line(
            point=point_style, strokeWidth=1.2, interpolate="step-after",
        ).encode(
            x=time_axis,
            y=alt.Y("direction:Q", title="Направление", scale=alt.Scale(domain=[-1.1, 1.1]),
                    axis=alt.Axis(values=[-1, 0, 1])),
            detail="segment:N", tooltip=[alt.Tooltip("time_utc:N", title="Время"),
                                         alt.Tooltip("direction:Q", title="Направление")],
        ).properties(height=280)
        st.altair_chart(prediction_chart, width="stretch")
        st.caption("−1 — вниз, 0 — нейтрально, 1 — вверх")
        if predictions.empty:
            if has_predictions:
                st.write("В выбранном периоде предсказаний нет. Выбери другой период или всю историю.")
                return
            status = data["status"]
            if status.get("status") == "WARMUP":
                st.write(f"Прогрев: {status.get('pointsCollected', 0)} / {status.get('expectedPoints', 1440)} баров")
            else:
                st.write("Предсказаний пока нет.")

    draw()


def chart_database(config_path="configs/marketscreener-trained.json", *, replay=False):
    config = json.loads((ROOT / config_path).read_text(encoding="utf-8"))
    return ROOT / config["replay_database" if replay else "database"]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/marketscreener-trained.json")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args(argv)
    render(chart_database(args.config, replay=args.replay))


if __name__ == "__main__":
    main()
