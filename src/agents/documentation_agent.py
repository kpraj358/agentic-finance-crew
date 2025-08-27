from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import os

class DocumentationAgent:
    def __init__(self, ticker: str, output_dir="reports"):
        self.ticker = ticker
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_text_report(self, analyst_insights: dict, predictions_df, forecast_days: int = 5) -> str:
        """
        Generate a plain-text report.
        """
        report = []
        report.append(f"📊 Financial Report for {self.ticker}\n")
        
        #Analyst insights
        report.append("=== Analyst Insights ===")
        for k, v in analyst_insights.items():
            report.append(f"{k}: {v}")
        
        report.append("\n=== Forecast Summary ===")
        model_name = predictions_df['Model Used'].iloc[0]
        report.append(f"Model Used: {model_name}")
        report.append(f"Next {forecast_days} Days Predictions:")
        
        # Format predictions row by row
        for _, row in predictions_df.head(forecast_days).iterrows():
            report.append(f"Day {row['Day']}: Predicted Close = {round(row['Predicted Close'], 2)}")

        return "\n".join(report)
    
    def save_pdf_report(self, analyst_insights: dict, predictions_df, filename="report.pdf"):
        """
        Save a PDF Report.
        """
        path = os.path.join(self.output_dir, filename)
        c = canvas.Canvas(path, pagesize=letter)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(100, 750, f"Financial Report: {self.ticker}")
        
        c.setFont("Helvetica", 12)
        y = 720
        c.drawString(100, y, "=== Analyst Insights ===")
        y -= 20
        for k, v in analyst_insights.items():
            c.drawString(100, y, f"{k}: {v}")
            y -= 15

        y -= 20
        c.drawString(100, y, "=== Forecast Summary ===")
        y -= 20
        c.drawString(100, y, f"Model Used: {predictions_df['Model Used'].iloc[0]}")
        y -= 20
        for _, row in predictions_df.head(5).iterrows():
            c.drawString(100, y, f"Day {row['Day']}: {round(row['Predicted Close'],2)}")
            y -= 15

        c.save()
        return path

if __name__ == "__main__":
    from src.utils import data_loader, preprocess
    from src.agents.analyst_agent import AnalystAgent
    from src.agents.model_selector_agent import ModelSelectorAgent

    # Load and preprocess
    df = data_loader.load_data("apple_stock.csv")
    df = preprocess.clean_stock_data(df)

    # Run agents
    analyst = AnalystAgent(df, "AAPL")
    insights = analyst.analyze()

    ticker = "AAPL"
    model_agent = ModelSelectorAgent(df, ticker)
    predictions = model_agent.forecast(steps=10)

    # Documentation Agent
    doc_agent = DocumentationAgent(ticker)
    text_report = doc_agent.generate_text_report(insights, predictions)
    print(text_report)

    filename="AAPL_report.pdf"
    pdf_path = doc_agent.save_pdf_report(insights, predictions, filename)
    print(f"✅ PDF saved at {pdf_path}")