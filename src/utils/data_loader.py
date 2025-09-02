import yfinance as yf
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

def fetch_stock_data(ticker: str, start: str, end: str) ->pd.DataFrame:
    """
    Fetch historical stock data using Yahoo Finance.

    Args:
        ticker (str): Stock ticker symbol (e.g., 'AAPL', 'MSFT').
        start (str): Start data in 'YYYY-MM-DD'.
        end (str): End date in 'YYYY-MM-DD'.

    Returns:
        pd.DataFrame: Stock price data.
    """
    stock = yf.download(ticker, start=start, end=end)
    stock.reset_index(inplace=True)

    stock["Daily Return"] = stock["Close"].pct_change()
    
    return stock

def save_data(df: pd.DataFrame, filename: str):
    """Save DataFrame as CSV in the data/ folder"""
    DATA_DIR.mkdir(exist_ok=True)
    filepath = DATA_DIR / filename
    df.to_csv(filepath, index = False)
    print(f"✅ Data saved to {filepath}")
    return filepath

def load_data(filename: str) -> pd.DataFrame:
    """Load dataset from the data/ folder."""
    filepath = DATA_DIR / filename
    return pd.read_csv(filepath)


