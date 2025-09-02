# src/models/xgb_model.py
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split

class XGBModel:
    def __init__(self):
        self.model = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=200)

    def fit(self, series):
        X, y = [], []
        for i in range(10, len(series)):
            X.append(series[i-10:i])
            y.append(series[i])
        X, y = np.array(X), np.array(y)
        self.model.fit(X, y)
        return self

    def predict(self, steps, series):
        preds = []
        last_seq = list(series[-10:])
        for _ in range(steps):
            X = np.array(last_seq[-10:]).reshape(1, -1)
            pred = self.model.predict(X)[0]
            preds.append(pred)
            last_seq.append(pred)
        return np.array(preds)
