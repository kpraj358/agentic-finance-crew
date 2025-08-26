import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor
import numpy as np

class ModelSelectorAgent:
    def __init__(self, df: pd.DataFrame, ticker: str):
        self.df = df.copy()
        self.ticker = ticker

    def select_model(self) -> str:
        """
        Selects the best model based on the characteristics of the data.
        - If time series with >200 points -> ARIMA
        - If smaller datset -> Linear Regression
        - If strong non-linearity suspected -> XGBoost
        Returns the name of the selected model.
        """

        n_points = len(self.df)
        if n_points > 200:
            return "ARIMA"
        elif 50 < n_points <= 200:
            return "Linear Regression"
        else:
            return "XGBoost"

    def forecast(self, steps: int = 30) -> pd.DataFrame:
        """
        Run forecast using the selected model.
        Returns a DataFrame with predictions.
        """
        model_type = self.select_model()
        close_prices = self.df["Close"].values

        if model_type == "ARIMA":
            model = ARIMA(close_prices, order = (5,1,0))
            fitted = model.fit()
            forecast = fitted.forecast(steps=steps)
            pred = pd.DataFrame({"Day": np.arange(1, steps+1), "Predicted Close": forecast})

        elif model_type == "LinearRegression":
            X = np.arange(len(close_prices)).reshape(-1,1)
            y = close_prices
            model = LinearRegression()
            model.fit(X, y)
            future_X = np.arange(len(close_prices), len(close_prices)+steps).reshape(-1,1)
            forecast = model.predict(future_X)
            pred = pd.DataFrame({"Day": np.arange(1, steps+1), "Predicted Close": forecast})
        
        else:  # XGBoost
            X = np.arange(len(close_prices)).reshape(-1,1)
            y = close_prices
            model = XGBRegressor(objective="reg:squarederror", n_estimators=100)
            model.fit(X, y)
            future_X = np.arange(len(close_prices), len(close_prices)+steps).reshape(-1,1)
            forecast = model.predict(future_X)
            pred = pd.DataFrame({"Day": np.arange(1, steps+1), "Predicted Close": forecast})

        pred["Model Used"] = model_type
        return pred
    
if __name__ == "__main__":
    from src.utils import data_loader, preprocess

    #Load and preprocess Apple data
    df = data_loader.load_data("apple_stock.csv")
    df = preprocess.clean_stock_data(df)

    ticker = "AAPL"
    agent = ModelSelectorAgent(df, "AAPL")
    preds = agent.forecast(steps=10)

    print("Model Selector Agent Output")
    print(preds)