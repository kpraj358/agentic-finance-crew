from src.utils import data_loader, preprocess
from src.agents.analyst_agent import AnalystAgent
from src.agents.model_selector_agent import ModelSelectorAgent
from src.agents.documentation_agent import DocumentationAgent

class Orchestrator:
    def __init__(self, ticker: str, data_path):
        self.ticker = ticker
        self.data_path = data_path
    
    def run_pipeline(self):
        # Step 1: Load + preprocess data
        df = data_loader.load_data(self.data_path)
        df = preprocess.clean_stock_data(df)

        #Step 2: Analyst Agent -> Insights
        analyst = AnalystAgent(df, self.ticker)
        insights = analyst.analyze()

        #Step 3: Model Selector Agent → Predictions
        model_agent = ModelSelectorAgent(df, self.ticker)
        predictions = model_agent.forecast(steps=30)

        # Step 4: Documentation Agent → Reports
        doc_agent = DocumentationAgent(self.ticker)
        text_report = doc_agent.generate_text_report(insights, predictions)
        pdf_path = doc_agent.save_pdf_report(insights, predictions, filename=f"{self.ticker}_report.pdf")

        return {
            "insights": insights,
            "predictions": predictions,
            "text_report": text_report,
            "pdf_path": pdf_path
        }
    
if __name__ == "__main__":
    orchestrator = Orchestrator("AAPL", "apple_stock.csv")
    result = orchestrator.run_pipeline()

    print("=== Orchestrator Output ===")
    print(result["text_report"])
    print(f"✅ PDF saved at {result['pdf_path']}")