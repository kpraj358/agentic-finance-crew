from src.utils import data_loader, preprocess
from src.agents.analyst_agent import AnalystAgent
from src.agents.model_selector_agent import ModelSelectorAgent
from src.agents.documentation_agent import DocumentationAgent
import pandas as pd

class Orchestrator:
    def __init__(self, ticker, forecast_days=30, df=None, start_date=None, end_date=None):
        self.ticker = ticker
        self.forecast_days = forecast_days
        self.df = df
        self.start_date = start_date
        self.end_date = end_date

    def run_pipeline(self):
        from src.utils.data_loader import load_data, fetch_stock_data

        if self.df is not None:
            df = self.df
        elif self.start_date and self.end_date:   # if ticker + date range
            df = fetch_stock_data(self.ticker, self.start_date, self.end_date)
        else:  # fallback: try CSV
            df = load_data(self.ticker)


        # Model selection
        model_selector = ModelSelectorAgent(df, self.forecast_days)
        model_results = model_selector.run()

        best_model = model_results["best_model"]
        metrics = model_results["metrics"]
        preds = model_results["forecasts"][best_model]

        predictions = pd.DataFrame({
            "Day": range(1, len(preds)+1),
            "Predicted Close": preds,
            "Model Used": best_model
        })

        # --- Step 3: Analyst Agent for insights ---
        analyst = AnalystAgent(df, self.ticker)
        insights = analyst.generate_insights()

        # --- Step 4: Documentation Agent (PDF report) ---
        doc_agent = DocumentationAgent(self.ticker)
        pdf_path = doc_agent.save_pdf_report(
            analyst_insights=insights,
            predictions_df=predictions,
            filename=f"{self.ticker}_report.pdf"
        )


        return {
            "df": df,
            "predictions": predictions,
            "metrics": metrics,
            "insights": insights,
            "pdf_path": pdf_path
        }
