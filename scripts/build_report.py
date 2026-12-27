from pathlib import Path
from xml.sax.saxutils import escape

import json
import numpy as np
import pandas as pd

from PIL import Image as PILImage
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, Image, PageBreak
)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
D = ROOT / "data/processed"

OUTPUT = R / "Northgate_AI_Stock_Predictor_Final_Report.pdf"

NAVY = colors.HexColor("#16324F")
TEAL = colors.HexColor("#087E8B")
PALE = colors.HexColor("#EEF4F7")

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="ReportBody", fontName="Helvetica",
    fontSize=10, leading=14, spaceAfter=8
))

styles.add(ParagraphStyle(
    name="ReportHeading", fontName="Helvetica-Bold",
    fontSize=21, leading=25, textColor=NAVY, spaceAfter=15
))

styles.add(ParagraphStyle(
    name="TableText", fontName="Helvetica",
    fontSize=8, leading=10
))

styles.add(ParagraphStyle(
    name="TableHeader", fontName="Helvetica-Bold",
    fontSize=8, leading=10, textColor=colors.white
))

story = []
WIDTH = A4[0] - 84


def text(value):
    story.append(Paragraph(escape(str(value)), styles["ReportBody"]))


def heading(title):

    if story:
        story.append(PageBreak())

    story.append(
        Paragraph(escape(title), styles["ReportHeading"])
    )


def table(df, widths=None):

    def format_value(value):
        if pd.isna(value):
            return "-"
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value)

    rows = [[
        Paragraph(escape(str(c)), styles["TableHeader"])
        for c in df.columns
    ]]

    rows += [[
        Paragraph(escape(format_value(v)), styles["TableText"])
        for v in row
    ] for row in df.itertuples(index=False, name=None)]

    col_widths = (
        [WIDTH * w / sum(widths) for w in widths]
        if widths else [WIDTH / len(df.columns)] * len(df.columns)
    )

    t = Table(rows, colWidths=col_widths, repeatRows=1)

    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, PALE]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, 0), 1, TEAL)
    ]))

    story.extend([t, Spacer(1, 10)])


def figure(filename, max_height=280):

    path = R / "figures" / filename

    if not path.exists():
        raise FileNotFoundError(path)

    with PILImage.open(path) as img:
        w, h = img.size

    scale = min(WIDTH / w, max_height / h)

    story.append(Image(str(path), width=w * scale, height=h * scale))
    story.append(Spacer(1, 8))


def indexed_csv(filename, index_name):
    df = pd.read_csv(R / filename, index_col=0)
    df.index.name = index_name
    return df.reset_index()


def footer(canvas, doc):

    canvas.setStrokeColor(TEAL)
    canvas.setLineWidth(1.2)
    canvas.line(42, A4[1] - 32, A4[0] - 42, A4[1] - 32)

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(NAVY)

    canvas.drawString(42, A4[1] - 25, "NORTHGATE | AI STOCK PREDICTOR")
    canvas.drawRightString(A4[0] - 42, 24, f"Page {doc.page}")

    canvas.drawString(42, 24, "Technical Research Report | Poonam Sunil Lonkar")


# Load actual experimental results.
market = pd.read_parquet(D / "market_cleaned.parquet")
panel = pd.read_parquet(D / "feature_panel.parquet")
macro = pd.read_parquet(ROOT / "data/raw/macro_data.parquet")
news = pd.read_parquet(D / "news_scored.parquet")
daily = pd.read_parquet(D / "sentiment_daily.parquet")
mc = pd.read_parquet(D / "portfolio_monte_carlo.parquet")
bt = pd.read_parquet(D / "portfolio_backtest.parquet")

features = json.loads((D / "feature_columns.json").read_text())

ml = pd.read_csv(R / "ml_metrics.csv").query("Split == 'test'")
dl = pd.read_csv(R / "dl_metrics.csv").query("Split == 'test'")
impact = pd.read_csv(R / "sentiment_ablation_impact.csv").query(
    "Split == 'test'"
)

weights = pd.read_csv(R / "portfolio_weights.csv")
risk = indexed_csv("portfolio_backtest_metrics.csv", "Strategy")
rec = pd.read_csv(R / "stock_recommendations.csv")
recommendation_metrics = pd.read_csv(R / "recommendation_backtest_metrics.csv")

risk_index = risk.set_index("Strategy")

difference = (
    risk_index.loc["Max_Sharpe", "Sharpe"]
    - risk_index.loc["Equal_Weight", "Sharpe"]
)


# PAGE 1
heading("Northgate AI Stock Predictor")

text("FINAL TECHNICAL PROJECT REPORT")
text("Prepared by Poonam Sunil Lonkar")
text("Quantitative finance, machine learning, deep learning, "
     "financial sentiment and portfolio intelligence.")

text("Executive Summary")

text("This project develops an end-to-end historical financial "
     "research platform with leakage-aware forecasting, comparative "
     "model evaluation, constrained portfolio optimization and "
     "interactive risk analytics.")

table(pd.DataFrame({
    "System Indicator": [
        "Market records", "Macro observations", "Modelling records",
        "Quantitative features", "Financial news records",
        "Forecasting architectures", "Simulated portfolios",
        "Automated tests passed"
    ],
    "Result": [
        len(market), len(macro), len(panel), len(features),
        len(news), 8, len(mc), "33 / 33"
    ]
}), [0.65, 0.35])

text("The study retains negative forecasting and portfolio results "
     "rather than tuning parameters retrospectively on test data. "
     "The platform is an educational research system, not a live "
     "investment advisory service.")


# PAGE 2
heading("1. System Architecture and Data Sources")

text("The project combines reusable Python modules, chronological "
     "Jupyter notebooks, automated validation and a Streamlit dashboard.")

table(pd.DataFrame({
    "Stage": [
        "Ingestion", "Cleaning", "Feature engineering",
        "Forecasting", "Sentiment", "Portfolio", "Deployment"
    ],
    "Method": [
        "Market prices, economic vintages and financial news",
        "Calendar alignment, missing-data and outlier validation",
        "Technical, macroeconomic and cross-market indicators",
        "Four classical ML and four deep learning architectures",
        "FinBERT, VADER and daily sentiment aggregation",
        "Mean-variance optimization and rolling backtesting",
        "Streamlit analytics and explainable research signals"
    ]
}), [0.28, 0.72])

text("Data Sources")

table(pd.DataFrame({
    "Source": ["Yahoo Finance", "FRED / ALFRED", "Financial News Dataset"],
    "Purpose": [
        "Historical adjusted prices, ETFs and market indices",
        "Initial-release interest rates, CPI and unemployment",
        "Timestamped article headlines and summaries"
    ]
}), [0.32, 0.68])

text("The macroeconomic initial-release CSV and news repository "
     "commit identifier are retained for reproducibility. Raw data "
     "and large model artifacts are excluded from source control.")


# PAGE 3
heading("2. Data Quality and Feature Engineering")

quality = pd.read_csv(R / "data_quality_report.csv")

columns = [
    "Rows_In", "Rows_Out", "Missing_Before",
    "Missing_After", "Invalid_OHLC", "Outliers_Z", "Outliers_IQR"
]

table(
    quality[columns].sum().rename_axis("Quality Indicator")
    .reset_index(name="Total"),
    [0.65, 0.35]
)

split = panel.groupby("Split").agg(
    Start=("Date", "min"),
    End=("Date", "max"),
    Records=("Date", "size")
).reindex(["train", "validation", "test"]).reset_index()

for col in ["Start", "End"]:
    split[col] = pd.to_datetime(split[col]).dt.strftime("%Y-%m-%d")

table(split)

text("Feature families include historical returns, moving averages, "
     "RSI, MACD, volatility, ATR, stochastic indicators, volume, "
     "sector returns, market beta, VIX and macroeconomic factors.")

text("Chronological partitions, purged target boundaries, "
     "training-only preprocessing and 60-session sequences reduce "
     "the risk of temporal leakage.")


# PAGE 4
heading("3. Financial Mathematics and EDA")

text("The system implements return calculations, covariance, "
     "correlation, beta, mean-variance mathematics, Sharpe, "
     "Sortino, drawdown, Calmar, historical VaR, CVaR and "
     "Student-t VaR. Block bootstrap estimates Sharpe uncertainty.")

text("Training-period analysis showed AAPL excess kurtosis of 6.445 "
     "and realized-volatility/VIX correlation of 0.795.")

financial = indexed_csv("financial_risk_metrics.csv", "Ticker")

table(financial[[
    "Ticker", "Annual_Return_%", "Annual_Volatility_%", "Sharpe"
]].rename(columns={
    "Annual_Return_%": "Annual Return %",
    "Annual_Volatility_%": "Volatility %"
}))

figure("gradient_descent_convergence.png", 220)

text("Manual gradient descent was cross-verified against "
     "Scikit-learn ordinary least squares.")


# PAGE 5
heading("4. Classical Machine Learning")

text("Ridge, Random Forest, XGBoost and SVR were evaluated using "
     "date-based expanding-window cross-validation, training-only "
     "scaling and one-day/five-day forecast targets.")

metric_cols = [
    "Model", "Horizon", "MAE", "Return_MAE",
    "Directional_Accuracy_%"
]

table(
    ml[metric_cols].sort_values(["Horizon", "MAE"])
    .rename(columns={
        "Return_MAE": "Return MAE",
        "Directional_Accuracy_%": "Direction %"
    }),
    [0.34, 0.12, 0.18, 0.18, 0.18]
)

figure("ml_baseline_comparison.png", 230)

text("Classical models did not consistently outperform the naive "
     "random walk. High price R-squared must not be interpreted "
     "as evidence of accurate return forecasting.")


# PAGE 6
heading("5. Deep Learning Forecasting")

text("LSTM, GRU, BiLSTM and Transformer models use 60-session "
     "sequences, multi-horizon targets, early stopping, gradient "
     "clipping and learning-rate scheduling.")

table(
    dl[metric_cols].sort_values(["Horizon", "MAE"])
    .rename(columns={
        "Return_MAE": "Return MAE",
        "Directional_Accuracy_%": "Direction %"
    }),
    [0.34, 0.12, 0.18, 0.18, 0.18]
)

figure("dl_learning_curves.png", 290)

text("Transformer achieved the lowest joint validation-training "
     "loss. LSTM delivered a five-day test price MAE of 3.74463 "
     "against 3.76571 for the naive baseline, an improvement "
     "of approximately 0.56%.")


# PAGE 7
heading("6. Financial News Sentiment")

text(f"FinBERT and VADER scored {len(news):,} aligned financial "
     f"news records and generated {len(daily):,} daily stock records.")

sentiment = indexed_csv("sentiment_summary.csv", "Ticker")

table(sentiment.rename(columns={
    "Mean_FinBERT": "Mean FinBERT",
    "Mean_VADER": "Mean VADER"
}))

text("FinBERT polarity is calculated as positive probability minus "
     "negative probability. VADER provides an independent "
     "lexicon-based sentiment measure.")

text("Additional features include three-day sentiment momentum, "
     "news availability, unusual news volume and market-wide mood. "
     "No-news sessions are distinguished from observed neutral sentiment.")

text("Limitations include uneven article coverage across companies, "
     "entity-matching uncertainty and truncation of article text "
     "to 96 tokens for CPU inference.")


# PAGE 8
heading("7. Sentiment Ablation and Forecast Uncertainty")

text("Random Forest and Transformer were selected for one-day "
     "and five-day sentiment experiments using validation performance. "
     "Both conditions were evaluated on identical temporal samples.")

table(impact[[
    "Model", "Horizon", "MAE_Improvement_%",
    "Return_MAE_Improvement_%", "Direction_Improvement_pp"
]].rename(columns={
    "MAE_Improvement_%": "Price MAE %",
    "Return_MAE_Improvement_%": "Return MAE %",
    "Direction_Improvement_pp": "Direction pp"
}), [0.30, 0.10, 0.20, 0.20, 0.20])

figure("sentiment_impact_analysis.png", 300)

text("Positive values indicate performance improvement and negative "
     "values indicate deterioration. Added information does not "
     "guarantee improved generalization.")

text("Empirical prediction bands are constructed from validation "
     "residual quantiles. Classical-model interval coverage was "
     "94.46% and 92.29% for the selected one-day and five-day models.")


# PAGE 9
heading("8. Portfolio Optimization")

text("Long-only Markowitz optimization uses Ledoit-Wolf covariance "
     "and blends 80% historical expected returns with 20% model "
     "forecasts. The annual risk-free rate is assumed to be 4%.")

allocation = weights[[
    "Ticker", "Max_Sharpe", "Min_Variance", "Equal_Weight"
]].copy()

allocation.iloc[:, 1:] *= 100

table(allocation.rename(columns={
    "Max_Sharpe": "Max Sharpe %",
    "Min_Variance": "Min Variance %",
    "Equal_Weight": "Equal Weight %"
}))

figure("portfolio_optimization.png", 260)

text("The allocation constraints enforce full investment, no short "
     "selling and a 30% maximum position at rebalancing. "
     "Monte Carlo analysis evaluates 20,000 feasible portfolios.")


# PAGE 10
heading("9. Out-of-Sample Backtesting and Risk")

text(f"The portfolio simulation covers {len(bt)} out-of-sample "
     "trading sessions with monthly rebalancing and 10 basis points "
     "of transaction cost per unit of traded notional.")

table(risk[[
    "Strategy", "Annual_Return_%", "Annual_Volatility_%",
    "Sharpe", "Max_Drawdown_%", "VaR_95_%", "CVaR_95_%"
]].rename(columns={
    "Annual_Return_%": "Return %",
    "Annual_Volatility_%": "Vol %",
    "Max_Drawdown_%": "DD %",
    "VaR_95_%": "VaR %",
    "CVaR_95_%": "CVaR %"
}), [0.28, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12])

figure("portfolio_risk_analysis.png", 220)

text(f"Realized Sharpe difference relative to equal weighting: "
     f"{difference:+.4f}. The optimized portfolio did not satisfy "
     "the intended Sharpe outperformance criterion.")

text("Historical results are affected by estimation error, "
     "forecast uncertainty, transaction costs and market regimes. "
     "The backtest assumes execution at the signal-date close "
     "and does not model execution delays or slippage.")


# PAGE 11
heading("10. Recommendation Engine and Dashboard")

text("The explainable composite score combines 50% forecast "
     "strength, 25% financial sentiment and a 25% risk penalty.")

text("Signals require a composite threshold of +/-0.25 with a "
     "minimum forecast magnitude of 0.1%. Rebalancing alerts "
     "identify allocation drift greater than five percentage points.")

table(rec.query("Horizon == 1")[[
    "Ticker", "Forecast_Return_%", "Composite_Score",
    "Signal", "Drift_pp", "Rebalance_Action"
]].rename(columns={
    "Forecast_Return_%": "Forecast %",
    "Composite_Score": "Score",
    "Drift_pp": "Drift pp"
}))

text("These are historical simulated signals, not current investment "
     "recommendations.")

text("Historical Recommendation Hit-Rate Backtest")

table(recommendation_metrics[[
    "Horizon", "Signal_Coverage_%",
    "Recommendation_Hit_Rate_%",
    "Buy_Hold_Matched_Hit_Rate_%",
    "Improvement_pp"
]].rename(columns={
    "Signal_Coverage_%": "Coverage %",
    "Recommendation_Hit_Rate_%": "Hit Rate %",
    "Buy_Hold_Matched_Hit_Rate_%": "Buy-Hold %",
    "Improvement_pp": "Difference pp"
}))

text("Hit-rates exclude HOLD signals and compare against buy-and-hold "
     "on identical actionable samples.")


text("The interactive Streamlit dashboard includes Overview, "
     "AI Forecast, Model Comparison, Portfolio, Risk Analytics, "
     "Sentiment and Recommendations. Controls support stock "
     "selection, forecast horizon, adjustable risk-free rate "
     "and recommendation scoring parameters.")

text("The dashboard supports empirical prediction bands, "
     "interactive charts and historical signal CSV export. "
     "Automated startup validation passed.")


# PAGE 12
heading("11. Validation, Reproducibility and Conclusions")

table(pd.DataFrame({
    "Milestone": [
        "Data engineering and EDA",
        "Financial mathematics and ML",
        "Deep learning and sentiment",
        "Portfolio, recommendations and dashboard",
        "Dataset reproducibility",
        "Portfolio Sharpe outperformance"
    ],
    "Outcome": [
        "8 tests passed", "8 tests passed", "8 tests passed",
        "9 tests passed", "Dataset rebuild and retraining verified",
        "Not achieved"
    ]
}), [0.65, 0.35])

text("Reproducibility commands:")
text("python -m src.pipeline data")
text("python -m src.pipeline train")
text("python -m pytest tests -q")
text("python -m streamlit run dashboard/app.py")

text("The dataset rebuild and automated retraining pipeline were "
     "successfully verified, including fresh-kernel execution of "
     "Weeks 2, 3 and 4 in the project environment.")

text("Conclusion: The project successfully implements an integrated "
     "financial research platform. Forecasting and portfolio results "
     "demonstrate the difficulty of market prediction. More complex "
     "models do not consistently outperform simple baselines.")
text("References and Data Sources")

text("Yahoo Finance: https://finance.yahoo.com/")
text("FRED: https://fred.stlouisfed.org/")
text("ALFRED: https://alfred.stlouisfed.org/")
text("Financial News Dataset: "
     "https://github.com/FelixDrinkall/financial-news-dataset")
text("FinBERT: https://huggingface.co/ProsusAI/finbert")


doc = SimpleDocTemplate(
    str(OUTPUT),
    pagesize=A4,
    rightMargin=42,
    leftMargin=42,
    topMargin=52,
    bottomMargin=42,
    title="Northgate AI Stock Predictor",
    author="Poonam Sunil Lonkar"
)

doc.build(story, onFirstPage=footer, onLaterPages=footer)

pages = len(PdfReader(str(OUTPUT)).pages)

assert 10 <= pages <= 15, f"Unexpected report length: {pages}"

print("Final report generated successfully.")
print("Total pages:", pages)
print("Saved to:", OUTPUT)