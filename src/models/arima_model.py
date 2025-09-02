# src/models/arima_model.py
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

class ARIMAModel:
    def __init__(self, order=(5, 1, 0)):
        self.order = order
        self.model_fit = None

    def fit(self, series):
        model = ARIMA(series, order=self.order)
        self.model_fit = model.fit()
        return self

    def predict(self, steps):
        preds = self.model_fit.forecast(steps=steps)
        return np.array(preds)
