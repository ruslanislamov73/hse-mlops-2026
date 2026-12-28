from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def read_predictions(file, label):
    if file is None:
        return None
    try:
        if isinstance(file, Path):
            frame = pd.read_csv(file)
        else:
            header = file.readline().decode("utf-8-sig")
            file.seek(0)
            sep = ";" if ";" in header else "\t" if "\t" in header else ","
            frame = pd.read_csv(file, sep=sep)
    except (ValueError, UnicodeError, OSError) as error:
        st.error(f"Не удалось прочитать CSV. {error}")
        st.stop()

    names = ["prediction", "predictions", "y_pred", "pred", "predicted_price", "estimated_price", "price_prediction", "прогноз"]
    column = next((c for c in frame if c.lower().strip() in names), None)
    selected = st.selectbox(f"Прогноз · {label}", frame.columns,
                            index=frame.columns.get_loc(column) if column else (0 if len(frame.columns) == 1 else None),
                            placeholder="Выберите столбец прогноза", key=label)
    if selected is None:
        st.info(f"{label} · укажите столбец прогноза в боковой панели")
        st.stop()
    raw = frame[selected].astype(str).str.replace(",", ".", regex=False)
    values = pd.to_numeric(raw, errors="coerce")
    values = values[np.isfinite(values)]
    if len(values) < len(frame):
        st.warning(f"{label} · пропущено строк без числового прогноза: {len(frame)-len(values)}")
    if values.empty:
        st.error(f"{label} · выберите столбец с числовыми прогнозами")
        st.stop()
    return values


st.set_page_config(page_title="Аренда в Лондоне", layout="wide")
st.title("Цена ночи в Лондоне")
st.caption("Сравнение прогнозов в фунтах · CSV с заголовками")
with st.sidebar:
    st.header("Выборки")
    base_file = st.file_uploader("Базовая выборка", type="csv")
    if base_file is None:
        base_file = Path(__file__).with_name("baseline.csv")
        st.caption("По умолчанию — июньские прогнозы на новых объявлениях.")
    base = read_predictions(base_file, "База")
    new_file = st.file_uploader("Новая выборка", type="csv")
    if new_file is None and st.checkbox("Показать сентябрь 2026", value=True):
        new_file = Path(__file__).with_name("new_sample.csv")
    new = read_predictions(new_file, "Новая")

samples = {"База": base}
if new is not None:
    samples["Новая"] = new
else:
    st.info("Для сравнения загрузите второй CSV в боковой панели.")

for name, values in samples.items():
    st.subheader(name)
    count, mean, median, upper = st.columns(4)
    count.metric("Объектов", len(values))
    mean.metric("Среднее", f"£{values.mean():,.2f}")
    delta = f"£{values.median()-base.median():+.2f}" if name == "Новая" else None
    median.metric("Медиана", f"£{values.median():,.2f}", delta, delta_color="off")
    upper.metric("90-й процентиль", f"£{values.quantile(.9):,.2f}")

left, right = st.columns(2)
with left:
    st.subheader("Распределение цен")
    bins = st.slider("Число интервалов", 5, 50, 20)
    edges = np.histogram_bin_edges(pd.concat(samples.values()), bins=bins)
    centers = (edges[1:] + edges[:-1]) / 2
    shares = {key: np.histogram(s, bins=edges)[0] / len(s) * 100
              for key, s in samples.items()}
    hist = pd.DataFrame(shares, index=centers).rename_axis("Цена").reset_index()
    hist = hist.melt("Цена", var_name="Выборка", value_name="Доля")
    bars = alt.Chart(hist).mark_bar().encode(
        x=alt.X("Цена:O", title="Середина интервала, £",
                axis=alt.Axis(format=".0f", labelOverlap=True, labelAngle=-45)),
        xOffset="Выборка:N",
        y=alt.Y("Доля:Q", title="Доля, %"),
        color="Выборка:N",
        tooltip=["Выборка", alt.Tooltip("Цена:Q", format=".2f"),
                 alt.Tooltip("Доля:Q", format=".2f")],
    ).properties(height=300)
    st.altair_chart(bars, width="stretch")
with right:
    st.subheader("Накопленная доля")
    st.caption("Для каждой цены — доля прогнозов не выше этой суммы.")
    cdf = {key: s.value_counts(normalize=True).sort_index().cumsum() * 100
           for key, s in samples.items()}
    curves = pd.DataFrame(cdf).sort_index().ffill().fillna(0)
    st.line_chart(curves, x_label="Цена, £", y_label="Доля, %")

st.caption("Интервалы общие. Доли позволяют сравнивать выборки разного размера. "
           "Без фактических цен по сдвигу прогнозов нельзя судить об ошибке модели.")
