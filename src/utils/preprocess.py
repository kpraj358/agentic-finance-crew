import pandas as pd

def clean_stock_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic preprocessingg for stock data:
        - Handle missing values
        - Add daily returns
    """
    # Ensure Date is numeric
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")

    df = df.dropna(subset=["Close", "Volume"])
    df = df.copy()
    df["Daily Return"] = df["Close"].pct_change()
    return df

if __name__ == "__main__":
    import data_loader

    df = data_loader.load_data("apple_stock.csv")
    clean_df = clean_stock_data(df)
    print(clean_df.head())