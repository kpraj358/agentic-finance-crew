import pandas as pd

def clean_stock_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic preprocessingg for stock data:
        - Handle missing values
        - Add daily returns
    """
    df = df.dropna()
    df["Daily Return"] = df["Close"].pct_change()
    return df

if __name__ == "__main__":
    import data_loader

    df = data_loader.load_data("apple_stock.csv")
    clean_df = clean_stock_data(df)
    print(clean_df.head())