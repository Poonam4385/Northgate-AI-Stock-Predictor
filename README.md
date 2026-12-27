# Northgate AI Stock Predictor

A quantitative financial research platform integrating machine learning,
deep learning, financial news sentiment, portfolio optimization and
interactive risk analytics.

## Project Highlights

- 10 equities, 7 sector ETFs and 2 market indices
- 47,804 historical market records
- 5,757 macroeconomic observations
- 22,490 modelling records
- 58 quantitative features and 12 sentiment features
- 8 forecasting architectures
- 19,817 scored financial news records
- 20,000 Monte Carlo portfolio simulations
- 33 passing automated tests
- Interactive seven-section Streamlit dashboard

## System Architecture

Historical Data → Validation → Feature Engineering → ML/DL Forecasting
→ Sentiment Analysis → Portfolio Optimization → Risk Analytics
→ Explainable Recommendations → Dashboard

## Technologies

Python, Pandas, NumPy, SciPy, Scikit-learn, XGBoost, PyTorch,
Hugging Face Transformers, NLTK, Streamlit and Plotly.

## Methodology

### Data Engineering

Historical adjusted stock prices, market indices, sector ETFs,
macroeconomic initial-release data and timestamped financial news.

Training, validation and testing use chronological partitions,
with target-boundary purging and training-only preprocessing.

### Forecasting

- Ridge Regression
- Random Forest
- XGBoost
- Support Vector Regression
- LSTM
- GRU
- Bidirectional LSTM
- Transformer

Forecasts are evaluated against a naive random-walk baseline using
price and return errors, directional accuracy and prediction intervals.

### Sentiment Intelligence

FinBERT and VADER financial news scoring, daily aggregation,
sentiment momentum, news spikes and market mood classification.

Text preprocessing removes URLs, ticker symbols and boilerplate, and expands financial abbreviations. VADER capitalization is preserved.

Controlled ablation experiments use matched evaluation samples.

### Portfolio Optimization

Markowitz mean-variance optimization, Ledoit-Wolf covariance,
maximum Sharpe and minimum variance portfolios, long-only allocations,
30% maximum stock weight and out-of-sample backtesting.

### Recommendation Engine

Adjustable forecast, sentiment and risk scoring with BUY, HOLD and SELL
research signals, explicit rebalancing actions and allocation drift alerts.
Historical recommendation hit-rates are compared with matched buy-and-hold samples.

## Key Findings

- LSTM produced a 5-day test price MAE of 3.74463 compared with
  the naive baseline of 3.76571, an improvement of approximately 0.56%.
- No evaluated model demonstrated consistent superiority across
  both price forecasting and directional accuracy.
- More sentiment features did not automatically improve forecast performance.
- Optimized portfolio Sharpe difference versus equal weight: -1.1208.
- 1-day recommendation hit-rate: 45.38% versus 53.36% matched buy-and-hold.
- 5-day recommendation hit-rate: 49.48% versus 56.89% matched buy-and-hold.
- All 33 automated tests passed.

Negative findings are retained to preserve scientific integrity.

## Project Structure

```text
Stock-AI-System/
├── config.yaml
├── requirements.txt
├── README.md
├── resources/
├── src/
│   ├── ingest.py
│   ├── clean.py
│   ├── features.py
│   ├── financial_math.py
│   ├── models_ml.py
│   ├── models_dl.py
│   ├── sentiment.py
│   ├── sentiment_experiment.py
│   ├── portfolio.py
│   ├── recommend.py
│   └── pipeline.py
├── notebooks/
├── tests/
├── reports/
└── dashboard/
    └── app.py
```

## Installation

Developed using Python 3.13 and CPU-based PyTorch.

```powershell
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Reproducibility

Rebuild the modelling dataset:

```powershell
python -m src.pipeline data
```

Retrain and evaluate all models:

```powershell
python -m src.pipeline train
```

Complete pipeline:

```powershell
python -m src.pipeline all
```

Run automated tests:

```powershell
python -m pytest tests -q
```

Launch the dashboard:

```powershell
python -m streamlit run dashboard/app.py
```

Open http://localhost:8501.

Both the dataset rebuild and automated retraining pipelines have
been executed successfully in the project environment, including
fresh-kernel execution of Weeks 2, 3 and 4.

Initial downloading and model training require internet access and
considerable CPU processing time.

## Data Sources

- Yahoo Finance: https://finance.yahoo.com/
- FRED: https://fred.stlouisfed.org/
- ALFRED: https://alfred.stlouisfed.org/
- Financial News Dataset:
  https://github.com/FelixDrinkall/financial-news-dataset
- FinBERT: https://huggingface.co/ProsusAI/finbert

Macro initial-release observations and the news dataset revision
are retained in the resources directory.

Large datasets, virtual environments and trained model caches are
excluded from version control.

## Limitations

The system uses historical data ending in December 2023.
Stock selection may introduce survivorship bias.
News coverage is uneven, and historical vendor data may be revised.
Prediction intervals do not guarantee future coverage.
Transaction costs are approximated and execution slippage is not modelled.

## Disclaimer

This project is intended for educational and research purposes only.
It is not a live trading platform or investment advisory service.