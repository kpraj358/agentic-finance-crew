# src/models/prophet_model.py
import pandas as pd
from prophet import Prophet

class ProphetModel:
    def __init__(self):
        self.model = Prophet(daily_seasonality=True)

    def fit(self, df):
        df = df.rename(columns={"Date": "ds", "Close": "y"})
        self.model.fit(df)
        return self

    def predict(self, periods):
        future = self.model.make_future_dataframe(periods=periods)
        forecast = self.model.predict(future)
        return forecast["yhat"].iloc[-periods:].values
