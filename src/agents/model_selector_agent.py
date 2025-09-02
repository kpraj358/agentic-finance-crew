# src/agents/model_selector_agent.py
import numpy as np
from src.models.arima_model import ARIMAModel
from src.models.prophet_model import ProphetModel
from src.models.xgb_model import XGBModel
from src.models.lstm_model import LSTMModel
from src.utils.evaluate import evaluate_model, build_metrics_table

class ModelSelectorAgent:
    def __init__(self, df, forecast_days=30):
        self.df = df.copy()
        self.forecast_days = forecast_days
        self.close_prices = df["Close"].values

    def run(self):
        train_size = int(len(self.close_prices) * 0.8)
        train, test = self.close_prices[:train_size], self.close_prices[train_size:]

        metrics, forecasts = [], {}

        # ARIMA
        try:
            arima = ARIMAModel().fit(train)
            preds = arima.predict(len(test))
            metrics.append(evaluate_model(test, preds, "ARIMA"))
            forecasts["ARIMA"] = arima.predict(self.forecast_days)
        except Exception as e:
            print("ARIMA failed:", e)

        # Prophet
        try:
            prophet = ProphetModel().fit(self.df.iloc[:train_size][["Date", "Close"]])
            preds = prophet.predict(len(test))
            metrics.append(evaluate_model(test, preds, "Prophet"))
            forecasts["Prophet"] = prophet.predict(self.forecast_days)
        except Exception as e:
            print("Prophet failed:", e)

        # XGBoost
        try:
            xgb = XGBModel().fit(train)
            preds = xgb.predict(len(test), train)
            metrics.append(evaluate_model(test, preds, "XGBoost"))
            forecasts["XGBoost"] = xgb.predict(self.forecast_days, self.close_prices)
        except Exception as e:
            print("XGBoost failed:", e)

        # LSTM
        try:
            lstm = LSTMModel().fit(train)
            preds = lstm.predict(len(test), train)
            metrics.append(evaluate_model(test, preds, "LSTM"))
            forecasts["LSTM"] = lstm.predict(self.forecast_days, self.close_prices)
        except Exception as e:
            print("LSTM failed:", e)

        # Pick best
        metrics_df = build_metrics_table(metrics)
        best_model = metrics_df.iloc[0]["Model"]

        return {
            "best_model": best_model,
            "metrics": metrics_df,
            "forecasts": forecasts
        }
