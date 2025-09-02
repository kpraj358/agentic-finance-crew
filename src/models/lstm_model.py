# src/models/lstm_model.py
import numpy as np
from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.preprocessing.sequence import TimeseriesGenerator

class LSTMModel:
    def __init__(self, seq_len=10, epochs=5):
        self.seq_len = seq_len
        self.epochs = epochs
        self.model = None

    def fit(self, series):
        series = np.array(series).reshape(-1, 1)
        generator = TimeseriesGenerator(series, series, length=self.seq_len, batch_size=1)

        model = Sequential([
            LSTM(50, activation="relu", input_shape=(self.seq_len, 1)),
            Dense(1)
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(generator, epochs=self.epochs, verbose=0)
        self.model = model
        return self

    def predict(self, steps, series):
        series = np.array(series).reshape(-1, 1)
        last_seq = series[-self.seq_len:]
        preds = []
        for _ in range(steps):
            x = last_seq.reshape(1, self.seq_len, 1)
            pred = self.model.predict(x, verbose=0)[0][0]
            preds.append(pred)
            last_seq = np.append(last_seq[1:], [[pred]], axis=0)
        return np.array(preds)
