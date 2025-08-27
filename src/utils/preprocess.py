import pandas as pd

def clean_stock_data(df):
    if df is None or df.empty:
        raise ValueError("❌ Stock data is empty. Please check ticker/date range.")

    df = df.copy()

    # 🔹 Flatten MultiIndex columns from yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if col[0] != "Date" else "Date" for col in df.columns]

    # Ensure "Date" is datetime
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])

    # If Close missing, fallback
    if "Close" not in df.columns:
        if "Adj Close" in df.columns:
            df["Close"] = df["Adj Close"]
        else:
            raise KeyError(f"❌ Neither 'Close' nor 'Adj Close' found. Columns: {df.columns.tolist()}")

    # Convert to numeric
    for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with no Close
    df = df.dropna(subset=["Close"])

    # Add Daily Return
    if "Close" in df.columns:
        df["Daily Return"] = df["Close"].pct_change()

    return df

if __name__ == "__main__":
    import data_loader

    df = data_loader.load_data("apple_stock.csv")
    clean_df = clean_stock_data(df)
    print(clean_df.head())