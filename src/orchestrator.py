from src.utils import data_loader, preprocess
from src.agents.analyst_agent import AnalystAgent
from src.agents.model_selector_agent import ModelSelectorAgent
from src.agents.documentation_agent import DocumentationAgent

class Orchestrator:
    def __init__(self, ticker: str,forecast_days: int = 7,  data_path: str = None, df = None, start_date = None, end_date = None):
        self.ticker = ticker
        self.forecast_days = forecast_days
        self.data_path = data_path
        self.df = df
        self.start_date = start_date
        self.end_date = end_date
    
    def run_pipeline(self):
        # Step 1: Load data
        if self.df is not None:
            df = self.df 
        elif self.data_path is not None:
            df = data_loader.load_data(self.data_path)
        elif self.start_date and self.end_date:
            df = data_loader.fetch_stock_data(self.ticker, self.start_date, self.end_date)
        else:
            raise ValueError("Provide either df, data_path, or (ticker + date range)")

        # Step 2: preprocess data
        df = preprocess.clean_stock_data(df)

        # Step 3: Analyst Agent -> Insights
        analyst = AnalystAgent(df, self.ticker)
        insights = analyst.analyze()

        # Step 4: Model Selector Agent → Predictions
        model_agent = ModelSelectorAgent(df, self.ticker)
        predictions = model_agent.forecast(steps = self.forecast_days)

        # Step 5: Documentation Agent → Reports
        doc_agent = DocumentationAgent(self.ticker)
        text_report = doc_agent.generate_text_report(insights, predictions, self.forecast_days)
        pdf_path = doc_agent.save_pdf_report(insights, predictions, f"{self.ticker}_report.pdf")

        return {
            "insights": insights,
            "predictions": predictions,
            "text_report": text_report,
            "pdf_path": pdf_path
        }
    
if __name__ == "__main__":
    orch = Orchestrator("AAPL", forecast_days=10, start_date="2022-01-01", end_date="2023-01-01")
    result = orch.run_pipeline()

    print("=== Orchestrator Output ===")
    print(result["text_report"])
    print(f"✅ PDF saved at {result['pdf_path']}")