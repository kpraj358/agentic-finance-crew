import streamlit as st
import pandas as pd
from src.orchestrator import Orchestrator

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

    # Show insights
    st.subheader("📌 Analyst Insights")
    for k, v in result["insights"].items():
        st.write(f"**{k}:** {v}")
    
    # Show predictions table
    st.subheader("📈 Forecast (Next Days)")
    st.dataframe(result["predictions"])

    # Show plots
    st.line_chart(result["predictions"].set_index("Day")["Predicted Close"])

    # Show text report
    st.subheader("📝 Report Summary")
    st.text(result["text_report"])

    # Download PDF
    with open(result["pdf_path"], "rb") as pdf_file:
        st.download_button(
            label="📥 Download Full PDF Report",
            data=pdf_file,
            file_name=f"{ticker}_report.pdf",
            mime="application/pdf"
        )
