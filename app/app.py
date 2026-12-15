"""Smog Watch Pakistan - Streamlit app (final version).

Run from the repo root:  streamlit run app/app.py
Needs app/data/app_data.csv and app/data/latest_forecast.csv.
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Smog Watch Pakistan", page_icon="🌫️", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "app_data.csv"
FORECAST_PATH = Path(__file__).parent / "data" / "latest_forecast.csv"
BAND_ORDER = ["Good-Moderate", "Sensitive", "Unhealthy", "Severe"]
BAND_COLORS = ["#8fc86b", "#f2c94c", "#f2994a", "#c0392b"]
REGIME_ORDER = ["Winter smog", "Cool, calm", "Warm, dry", "Windy, humid, rainy"]
REGIME_COLORS = ["#6c3483", "#5dade2", "#f5b041", "#48c9b0"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@st.cache_data
def load_data(path):
    return pd.read_csv(path, parse_dates=["date"])


def band_bars(shares, height=200):
    """Bar chart of band -> share (a DataFrame with columns band, share)."""
    return alt.Chart(shares).mark_bar().encode(
        x=alt.X("band:N", sort=BAND_ORDER, title=None),
        y=alt.Y("share:Q", title="Share", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("band:N", sort=BAND_ORDER, legend=None,
                        scale=alt.Scale(domain=BAND_ORDER, range=BAND_COLORS)),
    ).properties(height=height)


def calendar_chart(d, col, domain, colors, title):
    """Month x day-of-month grid, one coloured square per day."""
    d = d.assign(month=d["date"].dt.month.map(lambda m: MONTHS[m - 1]), day=d["date"].dt.day)
    return alt.Chart(d).mark_rect(stroke="white").encode(
        x=alt.X("day:O", title="Day of month"),
        y=alt.Y("month:O", sort=MONTHS, title=None),
        color=alt.Color(f"{col}:N", legend=alt.Legend(title=title),
                        scale=alt.Scale(domain=domain, range=colors)),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("aqi_band4:N", title="AQI band"),
                 alt.Tooltip("regime_name:N", title="Day type"), alt.Tooltip("pm2_5_mean:Q", title="PM2.5")],
    ).properties(height=300)


if not DATA_PATH.exists():
    st.error(f"Data file not found: {DATA_PATH}. Build app_data.csv in the notebook and put it there.")
    st.stop()

df = load_data(DATA_PATH)

# ---------- Sidebar ----------
st.sidebar.header("Choose a city")
city = st.sidebar.selectbox("City", sorted(df["city"].unique()))
city_df = df[df["city"] == city].sort_values("date").reset_index(drop=True)
first_day, last_day = city_df["date"].min().date(), city_df["date"].max().date()
latest = city_df.iloc[-1]
st.sidebar.caption(f"Data covers {first_day} to {last_day}. Values are modelled (CAMS via Open-Meteo), "
                   "not measured by ground sensors.")

st.title("🌫️ Smog Watch Pakistan")
st.caption("Daily air quality and weather for six Pakistani cities: patterns, day types, unusual days, "
           "and a next-day AQI band forecast.")

tab_over, tab_cal, tab_try, tab_check, tab_about = st.tabs(
    ["Overview & forecast", "Calendar & days", "Try it", "Model check", "About"])

# =====================================================================
# TAB 1: Overview and forecast
# =====================================================================
with tab_over:
    st.subheader(f"{city}: latest day in the data ({latest['date'].date()})")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PM2.5 (daily mean, µg/m³)", f"{latest['pm2_5_mean']:.1f}")
    c2.metric("AQI band", str(latest["aqi_band4"]))
    c3.metric("Day type (regime)", str(latest["regime_name"]))
    c4.metric("Unusual day?", "Yes" if latest["flag_iso"] else "No")

    if FORECAST_PATH.exists():
        fc_all = pd.read_csv(FORECAST_PATH, parse_dates=["last_data_day", "forecast_for"])
        fc_city = fc_all[fc_all["city"] == city]
        if not fc_city.empty:
            fc = fc_city.iloc[0]
            st.subheader(f"Forecast for {fc['forecast_for'].date()} (the day after the last day in the data)")
            f1, f2 = st.columns([1, 2])
            f1.metric("Predicted AQI band", str(fc["forecast_band"]))
            f1.caption("The forecast can only look one day past the last downloaded day.")
            probs = pd.DataFrame({"band": BAND_ORDER, "share": [float(fc[f"p_{b}"]) for b in BAND_ORDER]})
            f2.altair_chart(band_bars(probs, 180), width="stretch")
            f2.caption("Share of the forest's 300 trees voting for each band: a confidence hint, "
                       "not a calibrated probability.")
    else:
        st.caption("Forecast file not found (app/data/latest_forecast.csv).")

    st.subheader("PM2.5 over time")
    default_start = max(first_day, (city_df["date"].max() - pd.Timedelta(days=365)).date())
    start, end = st.slider("Date range", min_value=first_day, max_value=last_day,
                           value=(default_start, last_day))
    view = city_df[(city_df["date"].dt.date >= start) & (city_df["date"].dt.date <= end)]
    if view.empty:
        st.warning("No days in this range.")
    else:
        flagged = view[view["flag_iso"]]
        line = alt.Chart(view).mark_line().encode(
            x=alt.X("date:T", title="Date"), y=alt.Y("pm2_5_mean:Q", title="PM2.5 daily mean (µg/m³)"))
        pts = alt.Chart(flagged).mark_circle(color="red", size=70).encode(
            x="date:T", y="pm2_5_mean:Q",
            tooltip=["date:T", "pm2_5_mean:Q", "aqi_band4:N"])
        st.altair_chart((line + pts).properties(height=320).interactive(), width="stretch")
        st.caption("Red dots: days flagged as unusual by Isolation Forest (it looks at the whole daily profile).")

        left, right = st.columns(2)
        with left:
            st.markdown("**Days per AQI band**")
            bands = (view["aqi_band4"].value_counts().reindex(BAND_ORDER, fill_value=0)
                     .rename_axis("band").reset_index(name="days"))
            bar = alt.Chart(bands).mark_bar().encode(
                x=alt.X("band:N", sort=BAND_ORDER, title=None), y=alt.Y("days:Q", title="Days"),
                color=alt.Color("band:N", sort=BAND_ORDER, legend=None,
                                scale=alt.Scale(domain=BAND_ORDER, range=BAND_COLORS)))
            st.altair_chart(bar.properties(height=240), width="stretch")
        with right:
            st.markdown("**Day types (regimes)**")
            regimes = (view.groupby("regime_name")
                       .agg(days=("date", "count"), avg_pm25=("pm2_5_mean", "mean"),
                            avg_wind=("wind_mean", "mean"), avg_temp=("temp_mean", "mean"))
                       .round(1).sort_values("days", ascending=False))
            st.dataframe(regimes, width="stretch")

# =====================================================================
# TAB 2: Calendar and days
# =====================================================================
with tab_cal:
    years = sorted(city_df["date"].dt.year.unique())
    year = st.selectbox("Year", years, index=len(years) - 1)
    ydf = city_df[city_df["date"].dt.year == year]

    st.subheader(f"{city} {year}: AQI band of every day")
    st.altair_chart(calendar_chart(ydf, "aqi_band4", BAND_ORDER, BAND_COLORS, "AQI band"), width="stretch")
    st.subheader(f"{city} {year}: day type (regime) of every day")
    st.altair_chart(calendar_chart(ydf, "regime_name", REGIME_ORDER, REGIME_COLORS, "Day type"), width="stretch")
    st.caption("Hover over a square for the date, PM2.5, band and day type.")

    st.subheader("Look at one day")
    day = st.date_input("Pick a date", value=last_day, min_value=first_day, max_value=last_day)
    row = city_df[city_df["date"].dt.date == day]
    if row.empty:
        st.info("No data for that date.")
    else:
        r = row.iloc[0]
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("PM2.5 (µg/m³)", f"{r['pm2_5_mean']:.1f}")
        d2.metric("AQI band", str(r["aqi_band4"]))
        d3.metric("Day type", str(r["regime_name"]))
        d4.metric("Unusual day?", "Yes" if (r["flag_iso"] or r["flag_db"] or r["flag_iqr"]) else "No")
        if "pred_next_band" in city_df.columns and pd.notna(r.get("pred_next_band")):
            st.write(f"**Next day:** the model predicted **{r['pred_next_band']}**; "
                     f"what actually happened: **{r['actual_next_band']}**.")
        elif "actual_next_band" in city_df.columns and pd.notna(r.get("actual_next_band")):
            st.write(f"**Next day (actual):** {r['actual_next_band']}. "
                     "This day is before the model's test period, so no out-of-sample prediction is stored.")

    st.subheader("Find days by type")
    g1, g2 = st.columns(2)
    band_pick = g1.selectbox("AQI band", ["Any"] + BAND_ORDER)
    reg_pick = g2.selectbox("Day type (regime)", ["Any"] + REGIME_ORDER)
    sel = city_df
    if band_pick != "Any":
        sel = sel[sel["aqi_band4"] == band_pick]
    if reg_pick != "Any":
        sel = sel[sel["regime_name"] == reg_pick]
    st.write(f"{len(sel)} matching days in {city}. The 15 most recent:")
    st.dataframe(sel.sort_values("date", ascending=False).head(15)
                 [["date", "pm2_5_mean", "aqi_band4", "regime_name"]], width="stretch")

# =====================================================================
# TAB 3: Try it (what happened after similar days)
# =====================================================================
with tab_try:
    st.subheader("What usually happens the day after a day like this?")
    st.write("Set today's conditions. The app finds the most similar past days in this city and shows "
             "which AQI band came the **next** day.")
    if "actual_next_band" not in city_df.columns:
        st.info("This panel needs the actual_next_band column in app_data.csv.")
    else:
        hist = city_df.dropna(subset=["actual_next_band"])
        feats = {"pm2_5_mean": "PM2.5 (µg/m³)", "wind_mean": "Wind speed (km/h)",
                 "temp_mean": "Temperature (°C)", "humidity_mean": "Humidity (%)"}
        cols = st.columns(4)
        vals = {}
        for (col, label), slot in zip(feats.items(), cols):
            lo, hi = float(hist[col].min()), float(hist[col].max())
            default = min(max(float(latest[col]), lo), hi)
            vals[col] = slot.slider(label, lo, hi, default)
        k = st.slider("Number of similar days to compare", 10, 100, 40)

        spread = hist[list(feats)].std().replace(0, 1)
        z = (hist[list(feats)] - pd.Series(vals)) / spread
        nearest = hist.loc[np.sqrt((z ** 2).sum(axis=1)).nsmallest(k).index]
        shares = (nearest["actual_next_band"].value_counts(normalize=True)
                  .reindex(BAND_ORDER, fill_value=0).rename_axis("band").reset_index(name="share"))
        top = shares.sort_values("share", ascending=False).iloc[0]
        t1, t2 = st.columns([1, 2])
        t1.metric("Most common next-day band", str(top["band"]), f"{top['share']:.0%} of {k} similar days")
        t2.altair_chart(band_bars(shares, 200), width="stretch")
        st.caption("This is a simple 'similar days' lookup (nearest neighbours on PM2.5, wind, temperature and "
                   "humidity), not the random forest used for the forecast. Move the sliders to see it respond.")

# =====================================================================
# TAB 4: Model check
# =====================================================================
with tab_check:
    st.subheader("Predicted vs actual next-day band (test period, July 2025 onward)")
    if "pred_next_band" in city_df.columns and city_df["pred_next_band"].notna().any():
        ev = city_df.dropna(subset=["pred_next_band", "actual_next_band"]).copy()
        acc = (ev["pred_next_band"] == ev["actual_next_band"]).mean()
        pers = (ev["aqi_band4"].astype(str) == ev["actual_next_band"]).mean()
        m1, m2, m3 = st.columns(3)
        m1.metric(f"{city}: model accuracy", f"{acc:.1%}")
        m2.metric('"Tomorrow = today" accuracy', f"{pers:.1%}")
        m3.metric("Days compared", len(ev))

        n = st.selectbox("Show the last ... days", [60, 120, 240, len(ev)], index=1)
        recent = ev.tail(n).copy()
        recent["day_predicted"] = recent["date"] + pd.Timedelta(days=1)
        level = {b: i for i, b in enumerate(BAND_ORDER)}
        long = pd.concat([
            recent[["day_predicted"]].assign(series="Actual", level=recent["actual_next_band"].map(level)),
            recent[["day_predicted"]].assign(series="Model prediction", level=recent["pred_next_band"].map(level)),
        ])
        label_expr = "['Good-Moderate','Sensitive','Unhealthy','Severe'][datum.value]"
        chart = alt.Chart(long).mark_line(interpolate="step-after").encode(
            x=alt.X("day_predicted:T", title="Day being predicted"),
            y=alt.Y("level:Q", title="AQI band", axis=alt.Axis(values=[0, 1, 2, 3], labelExpr=label_expr)),
            color=alt.Color("series:N", title=None),
            strokeDash=alt.StrokeDash("series:N", legend=None))
        st.altair_chart(chart.properties(height=300), width="stretch")

        cm = (pd.crosstab(ev["actual_next_band"], ev["pred_next_band"])
              .reindex(index=BAND_ORDER, columns=BAND_ORDER, fill_value=0))
        cm.index.name = "actual (rows) / predicted (columns)"
        st.markdown("**Confusion table**")
        st.dataframe(cm, width="stretch")
        st.caption("Predictions here come from a model trained only on earlier days. The report's main score is "
                   "macro-F1 over all cities; accuracy is shown per city for easy reading.")
    else:
        st.info("No stored predictions found in app_data.csv.")

# =====================================================================
# TAB 5: About
# =====================================================================
with tab_about:
    st.markdown(
        "- **Data:** hourly air quality (CAMS model) and weather from Open-Meteo, six cities, Aug 2022 to Oct 2026, "
        "averaged to one row per city and day.\n"
        "- **AQI bands:** Good-Moderate, Sensitive, Unhealthy, Severe (the six official US bands, merged to four).\n"
        "- **Regimes:** K-means groups days into four types by pollution and weather.\n"
        "- **Unusual days:** red dots come from Isolation Forest; IQR and DBSCAN flags are in the day details.\n"
        "- **Forecast:** a random forest predicts the next day's AQI band from today's pollution, weather and "
        "recent trend.\n"
        "- **Try it:** a similar-days lookup, separate from the forest.\n"
        "- **Limits:** values are modelled, not measured; the data ends on the last day shown in the sidebar, "
        "so the forecast is for the day after that."
    )
