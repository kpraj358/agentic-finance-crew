import streamlit as st
import pandas as pd
from src.orchestrator import Orchestrator
import numpy as np
from src.ui.plots import make_future_dates, plot_forecast_dashboard

st.set_page_config(page_title="AI Financial Crew", page_icon="📊", layout="wide")

# Sidebar inputs
st.sidebar.header("⚙️ Configuration")
mode = st.sidebar.radio("Select Input Mode:", ["Upload CSV", "Enter Ticker"])

forecast_days = st.sidebar.slider("Forecast Days", min_value=5, max_value=60, value=30)

if mode == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    ticker = st.sidebar.text_input("Stock Ticker Symbol", value="AAPL")
else:
    ticker = st.sidebar.text_input("Enter Stock Ticker", value="AAPL")
    start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2022-01-01"))
    end_date = st.sidebar.date_input("End Date", pd.to_datetime("2023-01-01"))


if st.sidebar.button("Run Analysis"):
    st.info("⏳ Running multi-agent pipeline...")

    if mode == "Upload CSV" and uploaded_file is not None:
        # Load user-uploaded CSV
        df = pd.read_csv(uploaded_file)
        orchestrator = Orchestrator(ticker, forecast_days = forecast_days, df=df)
    elif mode == "Enter Ticker":
        orchestrator = Orchestrator(ticker, forecast_days = forecast_days, start_date=str(start_date), end_date=str(end_date))
    else:    # Fetch data dynamically from Yahoo Finance
        st.error("Please upload a CSV file or enter a ticker details.")
        st.stop()

    result = orchestrator.run_pipeline()

    # --- KPI cards (top) ---
    st.subheader("📌 Analyst Insights")

    cols = st.columns(3)

    # last close (from insights or df)
    last_close = float(result["insights"].get("Average Close", 0))

    # next-day prediction
    pred0 = float(result["predictions"]["Predicted Close"].iloc[0])

    cols[0].metric("Model", result["predictions"]["Model Used"].iloc[0])
    cols[1].metric("Next Day Forecast", f"${pred0:,.2f}")

    if last_close:
        change_pct = (pred0 - last_close) / last_close * 100
        cols[2].metric("Expected Δ", f"{change_pct:+.2f}%")
    else:
        cols[2].metric("Forecast Days", f"{len(result['predictions'])}d")

    # Show insights
    st.subheader("📌 Analyst Insights")
    for k, v in result["insights"].items():
        st.write(f"**{k}:** {v}")
    
    # Show predictions table
    st.subheader("📈 Forecast (Next Days)")
    st.dataframe(result["predictions"])

    # --- chart controls ---
    st.subheader("📈 Price & Forecast")

    c1, c2 = st.columns(2)
    show_ci = c1.checkbox("Show confidence band", value=True)
    show_ma_20 = c2.checkbox("Show MA20", value=True)
    show_ma_50 = c1.checkbox("Show MA50", value=True)
    show_ma_200 = c2.checkbox("Show MA200", value=True)

    # Historical df
    hist_df = result.get("df")  # <-- make sure orchestrator returns this!

    # Build forecast dates column (your predictions only have Day 1..N)
    if "Date" not in result["predictions"].columns:
        last_date = pd.to_datetime(hist_df["Date"]).max()
        future_dates = make_future_dates(last_date, steps=len(result["predictions"]))
        result["predictions"]["Date"] = future_dates

    # Build MA list
    ma_list = []
    if show_ma_20: ma_list.append(20)
    if show_ma_50: ma_list.append(50)
    if show_ma_200: ma_list.append(200)

    # Plotly pro chart
    fig = plot_forecast_dashboard(
        df_hist=hist_df,
        df_preds=result["predictions"],
        ticker=ticker,
        show_ma=ma_list,
        show_ci=show_ci
    )
    st.plotly_chart(fig, use_container_width=True)


    # Show text report in two columns
    st.subheader("📝 Report Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 Analyst Insights")
        for k, v in result["insights"].items():
            st.write(f"**{k}:** {v}")

    with col2:
        st.markdown("### 🔮 Forecast Summary")
        st.write(f"**Model Used:** {result['model']}")
        st.dataframe(result["predictions"].head(forecast_days))  # tabular view for clarity

    # Download PDF button at the bottom
    st.markdown("---")
    with open(result["pdf_path"], "rb") as pdf_file:
        st.download_button(
            label="📥 Download Full PDF Report",
            data=pdf_file,
            file_name=f"{ticker}_report.pdf",
            mime="application/pdf"
        )
