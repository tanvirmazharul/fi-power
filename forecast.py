"""Forecast tomorrow's hourly Finnish day-ahead electricity prices.

  python forecast.py backtest   walk-forward comparison with naive baselines
  python forecast.py predict    log tomorrow's forecast (run before ~13:00 CET)
"""
import json, pathlib, sys, urllib.parse, urllib.request
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

TZ = "Europe/Helsinki"
LOG = pathlib.Path("data/forecasts.csv")
WEATHER = "temperature_2m,wind_speed_100m,shortwave_radiation"


def get_json(url, **params):
    full = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(full, headers={"User-Agent": "fi-power"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)


def fetch_prices(start, end):
    """Hourly FI prices in EUR/MWh (15-minute prices are averaged)."""
    rows, day = [], start
    while day < end:
        stop = min(day + pd.Timedelta(days=90), end)
        iso = "%Y-%m-%dT%H:%M:%SZ"
        rows += get_json("https://dashboard.elering.ee/api/nps/price",
                         start=day.strftime(iso), end=stop.strftime(iso))["data"]["fi"]
        day = stop
    s = pd.Series({pd.Timestamp(r["timestamp"], unit="s", tz="UTC"): r["price"] for r in rows})
    return s.sort_index().resample("1h").mean().dropna()


def fetch_weather(start, end):
    """Weather as forecast at the time (not measured), for central-west Finland wind areas."""
    def call(url, **extra):
        h = get_json(url, latitude=64.0, longitude=24.5, hourly=WEATHER, timezone="UTC", **extra)["hourly"]
        return pd.DataFrame(h).assign(time=lambda d: pd.to_datetime(d["time"], utc=True)).set_index("time")

    today = pd.Timestamp.now("UTC").normalize()
    past = call("https://historical-forecast-api.open-meteo.com/v1/forecast",
                start_date=start.date(), end_date=(today - pd.Timedelta(days=1)).date())
    ahead = call("https://api.open-meteo.com/v1/forecast", forecast_days=4)
    both = pd.concat([past, ahead])
    return both[~both.index.duplicated(keep="last")].sort_index()


def build_features(prices, weather):
    """Every price feature is at least 24 h old, so nothing leaks from the target day."""
    end = max(prices.index.max() + pd.Timedelta(hours=48), prices.index.max())
    index = pd.date_range(prices.index.min(), end, freq="1h")
    p = prices.reindex(index)
    X = weather.reindex(index).copy()
    for lag in (48, 72, 168):
        X[f"lag_{lag}"] = p.shift(lag)
    X["lag_24"] = p.shift(24)
    X["prev_day_mean"] = p.shift(24).rolling(24, min_periods=20).mean()
    X["week_mean"] = p.shift(24).rolling(168, min_periods=120).mean()
    local = index.tz_convert(TZ)
    X["hour"], X["weekday"], X["month"] = local.hour, local.dayofweek, local.month
    return X, p


def train(X, y):
    model = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05,
                                          max_iter=300, random_state=0)
    known = y.notna()
    return model.fit(X[known], y[known])


def backtest(prices, weather, days=60):
    X, y = build_features(prices, weather)
    local_day = pd.Series(y.index.tz_convert(TZ).date, index=y.index)
    full = y.groupby(local_day).count()
    test_days = full[full >= 23].index[-days:]
    out, model = [], None
    for i, day in enumerate(test_days):
        target = local_day == day
        if i % 7 == 0:  # retrain weekly, only on data before the test day
            before = local_day < day
            model = train(X[before], y[before])
        out.append(pd.DataFrame({"actual": y[target], "model": model.predict(X[target]),
                                 "yesterday": X.loc[target, "lag_24"],
                                 "last_week": X.loc[target, "lag_168"]}))
    r = pd.concat(out).dropna()
    return r[["model", "yesterday", "last_week"]].sub(r["actual"], axis=0).abs().mean()


def predict(prices, weather, now):
    tomorrow = (now.tz_convert(TZ) + pd.Timedelta(days=1)).date()
    X, y = build_features(prices, weather)
    target = X.index.tz_convert(TZ).date == tomorrow
    # Finland's first hour of the day is published with the previous market day, so allow it
    if y[target].notna().sum() > 1:
        raise SystemExit("Tomorrow's prices are already published: not logging a late forecast.")
    if y[X.index.tz_convert(TZ).date == now.tz_convert(TZ).date()].notna().sum() < 20:
        raise SystemExit("Today's prices are missing: check the data source.")
    before = X.index.tz_convert(TZ).date < tomorrow
    model = train(X[before], y[before])
    return pd.DataFrame({"time": X.index[target], "forecast": model.predict(X[target]).round(2),
                         "baseline": X.loc[target, "lag_24"].values, "made_at": now.isoformat()})


def save(new):
    if LOG.exists():
        old = pd.read_csv(LOG, parse_dates=["time"])
        new = pd.concat([old, new[~new["time"].isin(old["time"])]])  # never overwrite a forecast
    LOG.parent.mkdir(exist_ok=True)
    new.to_csv(LOG, index=False)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "predict"
    now = pd.Timestamp.now("UTC")
    start = now.normalize() - pd.Timedelta(days=540)
    prices = fetch_prices(start, now.normalize() + pd.Timedelta(days=2))
    weather = fetch_weather(start, now)
    if command == "backtest":
        print("Mean absolute error, EUR/MWh, last 60 days:")
        print(backtest(prices, weather).round(2).to_string())
    else:
        save(predict(prices, weather, now))
        print("Saved forecast to", LOG)
