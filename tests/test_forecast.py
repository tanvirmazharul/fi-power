import numpy as np
import pandas as pd
import pytest
from forecast import backtest, build_features, predict


def data(days=90):
    i = pd.date_range("2026-01-01", periods=days * 24, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    wind = pd.Series(rng.uniform(0, 40, len(i)), index=i)
    prices = 80 - wind + 20 * np.sin(2 * np.pi * i.hour / 24)
    return prices, pd.DataFrame({"wind": wind})


def test_no_feature_uses_the_last_24_hours():
    prices, weather = data()
    changed = prices.copy()
    changed.iloc[-24:] += 1000
    a, b = build_features(prices, weather)[0], build_features(changed, weather)[0]
    pd.testing.assert_frame_equal(a.loc[:prices.index[-1]], b.loc[:prices.index[-1]])


def test_model_learns_a_known_signal():
    mae = backtest(*data(), days=14)
    assert mae["model"] < mae["yesterday"]


def test_late_forecast_is_rejected():
    prices, weather = data()
    with pytest.raises(SystemExit):
        predict(prices, weather, prices.index[-72])
