import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def make_future_dates(last_date: pd.Timestamp, steps: int) -> pd.DatetimeIndex:
    """Business-day future dates for forecast horizon."""
    # If you prefer calendar days, use freq='D'
    return pd.bdate_range(start=last_date + pd.tseries.offsets.BDay(1), periods=steps)

def add_simple_confidence_bands(preds_series: pd.Series, df_hist: pd.DataFrame, level: float = 0.90) -> tuple[pd.Series, pd.Series]:
    """
    Very simple CI using recent daily return volatility (heuristic).
    Not statistical ARIMA CI, but visually helpful for UI.
    """
    z = 1.64 if abs(level-0.90) < 1e-6 else 1.96  # 90% or default ~95%
    # use last 60 trading days of volatility if available
    vol = df_hist["Daily Return"].dropna().tail(60).std()
    if pd.isna(vol) or vol == 0:
        vol = 0.01  # fallback 1%
    steps = np.arange(1, len(preds_series) + 1)
    scale = np.sqrt(steps)  # random walk-ish scaling
    band = preds_series * (z * vol * scale)
    lower = preds_series - band
    upper = preds_series + band
    return lower, upper

def plot_forecast_dashboard(
    df_hist: pd.DataFrame,
    df_preds: pd.DataFrame,
    ticker: str,
    show_ma: list[int] = [20, 50, 200],
    show_ci: bool = True,
):
    """
    df_hist: expects columns Date, Open, High, Low, Close, Volume
    df_preds: expects columns Date, Predicted Close (and optionally Lower/Upper)
    """
    # Ensure datetime + sort
    df_hist = df_hist.copy()
    df_hist["Date"] = pd.to_datetime(df_hist["Date"])
    df_hist = df_hist.sort_values("Date")
    df_hist.set_index("Date", inplace=True)

    df_preds = df_preds.copy()
    df_preds["Date"] = pd.to_datetime(df_preds["Date"])

    last_hist_date = df_hist.index.max()

    # Compute moving averages
    for w in show_ma:
        ma_col = f"MA{w}"
        if ma_col not in df_hist.columns:
            df_hist[ma_col] = df_hist["Close"].rolling(window=w).mean()

    # Build figure (secondary y not needed here, but template ready)
    fig = make_subplots(rows=1, cols=1, shared_xaxes=True, specs=[[{"secondary_y": False}]])

    # 1) Candlesticks for historical
    fig.add_trace(
        go.Candlestick(
            x=df_hist.index,
            open=df_hist["Open"], high=df_hist["High"],
            low=df_hist["Low"], close=df_hist["Close"],
            name="Historical",
            increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
            showlegend=True
        ),
        row=1, col=1
    )

    # 2) Moving Averages
    colors = {20: "#42a5f5", 50: "#ab47bc", 200: "#ffa726"}
    for w in show_ma:
        ma_col = f"MA{w}"
        if ma_col in df_hist.columns:
            fig.add_trace(
                go.Scatter(
                    x=df_hist.index, y=df_hist[ma_col],
                    mode="lines",
                    line=dict(color=colors.get(w, "#888"), width=1.5),
                    name=f"MA{w}"
                ),
                row=1, col=1
            )

    # 3) Forecast line (dashed)
    fig.add_trace(
        go.Scatter(
            x=df_preds["Date"],
            y=df_preds["Predicted Close"],
            mode="lines+markers",
            line=dict(color="#ff9800", width=2, dash="dash"),
            marker=dict(size=5),
            name="Forecast"
        ),
        row=1, col=1
    )

    # 4) Confidence Interval (optional)
    if show_ci:
        # If CI not provided, build a simple one from volatility
        if not {"Lower", "Upper"}.issubset(df_preds.columns):
            lower, upper = add_simple_confidence_bands(df_preds["Predicted Close"], df_hist)
            df_preds["Lower"] = lower
            df_preds["Upper"] = upper

        fig.add_trace(
            go.Scatter(
                x=pd.concat([df_preds["Date"], df_preds["Date"][::-1]]),
                y=pd.concat([df_preds["Upper"], df_preds["Lower"][::-1]]),
                fill="toself", fillcolor="rgba(255,152,0,0.15)",
                line=dict(color="rgba(255,152,0,0)"),
                hoverinfo="skip",
                name="Forecast CI"
            ),
            row=1, col=1
        )

    # 5) vertical marker separating history & forecast
    fig.add_vline(x=last_hist_date, line_width=1, line_dash="dot", line_color="#9e9e9e")

    # Layout polish
    fig.update_layout(
        title=f"<b>{ticker}</b> — Historical & Forecast",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=60, b=10),
        height=600
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eee")
    fig.update_yaxes(showgrid=True, gridcolor="#f5f5f5", tickprefix="$")

    return fig


