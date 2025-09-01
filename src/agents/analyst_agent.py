import pandas as pd
import numpy as np

class AnalystAgent:
    def __init__(self, df: pd.DataFrame, ticker: str):
        self.df = df.copy()
        self.ticker = ticker

    def get_summary_stats(self) -> dict:
        """
        Generate summary stats for stock data.
        """
        summary = {
            "Ticker": self.ticker,
            "Start Date": str(self.df["Date"].min()),
            "End Date": str(self.df["Date"].max()),
            "Total Days": len(self.df),
            "Average Close": round(self.df["Close"].mean(), 2),
            "Max Close": round(self.df["Close"].max(), 2),
            "Min Close": round(self.df["Close"].min(), 2),
            "Volatility": round(self.df["Daily Return"].std(), 4),
            "Average Volume": int(self.df["Volume"].mean())
        }
        return summary

    def detect_trend(self) -> str:
        """
        Simple trend detection based on overall price movement.
        """
        start_price = self.df["Close"].iloc[0]
        end_price = self.df["Close"].iloc[-1]
        change_pct = ((end_price - start_price)/start_price) * 100

        if change_pct > 5:
            trend = f"📈 Uptrend (+{change_pct:.2f}%)"
        elif change_pct < -5:
            trend = f"📉 Downtrend ({change_pct:.2f}%)"
        else:
            trend = f"➖ Sideways ({change_pct:.2f}%)"
        return trend
    
    def analyze(self) -> dict:
        """
        Run full analysis.
        """
        results = self.get_summary_stats()
        results["Trend"] = self.detect_trend()
        return results

