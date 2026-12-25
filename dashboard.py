import pandas as pd
import streamlit as st
from forecast import LOG, TZ, fetch_prices

st.title("Finnish electricity price forecast")
if not LOG.exists():
    st.info("No forecasts yet. Run: python forecast.py predict")
    st.stop()

log = pd.read_csv(LOG, parse_dates=["time"]).set_index("time")
actual = st.cache_data(ttl=3600)(fetch_prices)(log.index.min(), log.index.max() + pd.Timedelta(hours=1))
log["actual"] = actual.reindex(log.index)
scored = log.dropna(subset=["actual", "forecast", "baseline"])

if len(scored):
    a, b = st.columns(2)
    a.metric("Model error (EUR/MWh)", f"{(scored.forecast - scored.actual).abs().mean():.1f}")
    b.metric("'Same as yesterday' error", f"{(scored.baseline - scored.actual).abs().mean():.1f}")
    st.caption(f"Based on {len(scored)} scored hours.")
st.line_chart(log[["forecast", "actual", "baseline"]].tz_convert(TZ).tail(24 * 7))
