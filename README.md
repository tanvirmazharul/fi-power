# Finnish electricity price forecaster

Predicts tomorrow's hourly day-ahead prices in Finland before they are published,
logs each forecast, and scores it against reality and a "same as yesterday" baseline.

    pip install -r requirements.txt
    python forecast.py backtest
    python forecast.py predict
    streamlit run dashboard.py

- Model: scikit-learn histogram gradient boosting, absolute error loss.
- Features: price lags of 24 h or more, calendar, forecast wind, temperature and sunlight.
- Data: Elering dashboard API (prices), Open-Meteo (weather).
- Automation: GitHub Actions makes and commits a forecast every morning.

## Results
Add the backtest output here, then the live error after two weeks or more.

## Limitations
One weather location, and no demand, nuclear outage or transmission data.
Historical weather forecasts are stitched from short lead times, so the backtest
is likely somewhat optimistic compared with live use. Price spikes are hard.

Built with AI assistance.
