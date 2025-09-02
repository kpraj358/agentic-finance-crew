import pandas as pd
import numpy as np

class AnalystAgent:
    def __init__(self, df, ticker):
        self.df = df
        self.ticker = ticker

    def generate_insights(self):
        last_close = float(self.df["Close"].iloc[-1])
        first_close = float(self.df["Close"].iloc[0])

        trend = "📈 Uptrend" if last_close > first_close else "📉 Downtrend"

        insights = {
            "Ticker": self.ticker,
            "Start Date": str(self.df["Date"].min()),
            "End Date": str(self.df["Date"].max()),
            "Total Days": len(self.df),
            "Average Close": round(self.df["Close"].mean(), 2),
            "Max Close": round(self.df["Close"].max(), 2),
            "Min Close": round(self.df["Close"].min(), 2),
            "Volatility": round(self.df["Close"].pct_change().std() * 100, 2),
            "Average Volume": int(self.df["Volume"].mean()),
            "Trend": trend
        }
        return insights
