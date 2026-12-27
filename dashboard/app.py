import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingest import load_config
from src.portfolio import estimate_moments, optimize_portfolio
from src.recommend import build_recommendations

st.set_page_config(
    page_title="Northgate AI Stock Predictor",
    page_icon="📈",
    layout="wide"
)

CFG = load_config(ROOT)
DATA = ROOT / "data/processed"
REPORTS = ROOT / "reports"


@st.cache_data
def load_data():
    return {
        "market": pd.read_parquet(DATA / "market_cleaned.parquet"),
        "forecasts": pd.read_parquet(
            DATA / "sentiment_ablation_predictions.parquet"
        ),
        "sentiment": pd.read_parquet(DATA / "sentiment_daily.parquet"),
        "news": pd.read_parquet(DATA / "news_scored.parquet"),
        "metrics": pd.read_csv(REPORTS / "all_model_metrics.csv"),
        "ablation": pd.read_csv(REPORTS / "sentiment_ablation_metrics.csv"),
        "impact": pd.read_csv(REPORTS / "sentiment_ablation_impact.csv"),
        "recommendation_metrics": pd.read_csv(
    REPORTS / "recommendation_backtest_metrics.csv"
),
        "weights": pd.read_csv(REPORTS / "portfolio_weights.csv"),
        "frontier": pd.read_csv(REPORTS / "portfolio_frontier.csv"),
        "simulated": pd.read_parquet(
            DATA / "portfolio_monte_carlo.parquet"
        ),
        "backtest": pd.read_parquet(DATA / "portfolio_backtest.parquet"),
        "risk": pd.read_csv(
            REPORTS / "portfolio_backtest_metrics.csv", index_col=0
        ),
        "rebalances": pd.read_csv(
            REPORTS / "portfolio_rebalances.csv", parse_dates=["Date"]
        )
    }


def select_forecast(data, horizon):

    selected = (
        data["ablation"]
        .query("Horizon == @horizon and Split == 'validation'")
        .sort_values("Return_MAE")
        .iloc[0]
    )

    df = data["forecasts"]

    predictions = df.loc[
        (df["Horizon"] == horizon)
        & (df["Model"] == selected["Model"])
        & (df["Condition"] == selected["Condition"])
    ]

    return selected, predictions


def chart(fig):
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=20, r=20, t=55, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)


D = load_data()

st.title("Northgate AI Stock Predictor")

st.caption(
    "Financial forecasting, sentiment intelligence and quantitative "
    "portfolio analytics | Historical research system"
)

st.sidebar.header("Analysis Controls")

ticker = st.sidebar.selectbox("Select stock", CFG["tickers"])

horizon = st.sidebar.radio(
    "Forecast horizon", CFG["horizons"],
    format_func=lambda x: f"{x} trading day(s)"
)

rf = st.sidebar.slider(
    "Annual risk-free rate (%)", 0.0, 10.0, 4.0, 0.25
) / 100

selected, predictions = select_forecast(D, horizon)

prices = D["market"].pivot(
    index="Date", columns="Ticker", values="Adj Close"
).sort_index()

bt = D["backtest"].set_index("Date")

strategies = ["Max_Sharpe", "Min_Variance", "Equal_Weight", "Benchmark"]

nav = bt[[f"NAV_{s}" for s in strategies]].copy()
nav.columns = strategies

# Recalculate allocation snapshot using the selected risk-free rate.
_, signals = select_forecast(D, 1)

signals = signals.query("Split == 'test'")
asof = signals["Date"].max()

forecast = (
    signals.loc[signals["Date"] == asof]
    .set_index("Ticker")["Predicted_Return"]
    .reindex(CFG["tickers"])
)

history = prices[CFG["tickers"]].pct_change(
    fill_method=None
).loc[:asof].tail(252)

mu, cov = estimate_moments(history, forecast.to_numpy())

weights = D["weights"].copy()

weights["Max_Sharpe"] = weights["Ticker"].map(
    dict(zip(
        CFG["tickers"],
        optimize_portfolio(
            mu, cov, CFG["portfolio"]["max_weight"], rf
        )
    ))
)

tabs = st.tabs([
    "Overview", "AI Forecast", "Model Comparison",
    "Portfolio", "Risk Analytics", "Sentiment", "Recommendations"
])


# 1. OVERVIEW
with tabs[0]:

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Stocks", len(CFG["tickers"]))
    c2.metric("Market records", f"{len(D['market']):,}")
    c3.metric("Financial news", f"{len(D['news']):,}")
    c4.metric("AI architectures", 8)
    mood = D["sentiment"].loc[
        D["sentiment"]["Date"] == asof
    ].iloc[0]

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(mood["Market_FinBERT"]),
        title={"text": f"Historical Market Mood: {mood['Market_Mood']}"},
        gauge={
            "axis": {"range": [-1, 1]},
            "steps": [
                {"range": [-1, -0.1], "color": "#FCA5A5"},
                {"range": [-0.1, 0.1], "color": "#E2E8F0"},
                {"range": [0.1, 1], "color": "#86EFAC"}
            ]
        }
    ))

    chart(fig)

    st.subheader("Historical Market Performance")

    data = prices.loc[CFG["start_date"]:,
                      [ticker, CFG["benchmark"]]]

    indexed = data.div(data.iloc[0]).mul(100)

    chart(px.line(
        indexed, title="Rebased Stock and Benchmark Performance"
    ))

    st.subheader("Forecast Selection")

    st.write(
        f"**Model:** {selected['Model']} | "
        f"**Condition:** {selected['Condition']} | "
        f"**Horizon:** {horizon} day(s)"
    )

    st.caption("Model selection is based on validation return MAE.")


# 2. AI FORECAST
with tabs[1]:

    st.subheader(f"{ticker} — {horizon}-Day Forecast")

    stock = predictions.query("Ticker == @ticker")

    val = stock.query("Split == 'validation'")
    test = stock.query("Split == 'test'").copy()

    residual = val["Actual_Return"] - val["Predicted_Return"]

    lower, upper = np.quantile(residual, [0.025, 0.975])

    test["Lower"] = test["Price"] * np.exp(
        test["Predicted_Return"] + lower
    )

    test["Upper"] = test["Price"] * np.exp(
        test["Predicted_Return"] + upper
    )

    test = test.sort_values("Target_Date")

    coverage = test["Actual_Price"].between(
        test["Lower"], test["Upper"]
    ).mean() * 100

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Price MAE",
        f"{abs(test['Actual_Price'] - test['Predicted_Price']).mean():.3f}"
    )

    c2.metric("Interval coverage", f"{coverage:.1f}%")
    c3.metric("Selected model", selected["Model"])

    fig = go.Figure()

    fig.add_scatter(
        x=test["Target_Date"], y=test["Lower"],
        line=dict(width=0), showlegend=False
    )

    fig.add_scatter(
        x=test["Target_Date"], y=test["Upper"],
        fill="tonexty", fillcolor="rgba(37,99,235,0.15)",
        line=dict(width=0), name="95% Empirical Prediction Band"
    )

    fig.add_scatter(
        x=test["Target_Date"], y=test["Actual_Price"],
        name="Actual adjusted price"
    )

    fig.add_scatter(
        x=test["Target_Date"], y=test["Predicted_Price"],
        name="Predicted adjusted price"
    )

    chart(fig)

    st.caption(
        "Prediction bands use validation residual quantiles. "
        "Nominal 95% coverage is not guaranteed."
    )


# 3. MODEL COMPARISON
with tabs[2]:

    st.subheader("Classical ML and Deep Learning")

    results = D["metrics"].query(
        "Split == 'test' and Horizon == @horizon"
    )

    metric = st.selectbox(
        "Evaluation metric",
        ["MAE", "RMSE", "Return_MAE", "Directional_Accuracy_%", "R2"]
    )

    ascending = metric not in ["R2", "Directional_Accuracy_%"]

    chart(px.bar(
        results.sort_values(metric, ascending=ascending),
        x="Model", y=metric, color="Model",
        title=f"Out-of-Sample Comparison — {metric}"
    ))

    st.dataframe(
        results.round(5), use_container_width=True, hide_index=True
    )

    st.subheader("Sentiment Ablation Experiment")

    st.dataframe(
        D["impact"].query("Split == 'test'").round(4),
        use_container_width=True, hide_index=True
    )

    st.caption(
        "High price R² alone does not establish forecasting skill. "
        "Compare return errors and directional accuracy against baselines."
    )


# 4. PORTFOLIO
with tabs[3]:

    st.subheader("Efficient Frontier and Portfolio Allocation")

    mc = D["simulated"].copy()

    mc["Sharpe"] = (
        mc["Expected_Return"] - rf
    ) / mc["Volatility"]

    mc["Volatility_%"] = mc["Volatility"] * 100
    mc["Expected_Return_%"] = mc["Expected_Return"] * 100

    fig = px.scatter(
        mc, x="Volatility_%", y="Expected_Return_%",
        color="Sharpe", color_continuous_scale="Viridis",
        render_mode="webgl",
        title="20,000 Feasible Portfolios"
    )

    fig.add_scatter(
        x=D["frontier"]["Volatility"] * 100,
        y=D["frontier"]["Expected_Return"] * 100,
        mode="lines",
        line=dict(color="red", width=3),
        name="Efficient Frontier"
    )

    chart(fig)

    allocations = weights.set_index("Ticker")[
        ["Max_Sharpe", "Min_Variance", "Equal_Weight"]
    ] * 100

    chart(px.bar(
        allocations, barmode="group",
        title="Portfolio Allocation (%)"
    ))

    st.dataframe(
        allocations.round(2), use_container_width=True
    )
    chart(px.pie(
        weights.assign(
            Allocation=weights["Max_Sharpe"].clip(lower=0) * 100
        ),
        names="Ticker",
        values="Allocation",
        hole=0.4,
        title="Maximum Sharpe Portfolio Allocation"
    ))
    chart(px.line(nav, title="Historical Portfolio Growth"))

    st.caption(
        "Risk-free-rate changes affect the allocation snapshot. "
        "The historical backtest remains fixed at its original 4% assumption."
    )


# 5. RISK ANALYTICS
with tabs[4]:

    st.subheader("Portfolio Risk and Performance")

    st.dataframe(
        D["risk"].round(4), use_container_width=True
    )

    drawdown = nav.div(nav.cummax().clip(lower=1)).sub(1).mul(100)

    chart(px.line(drawdown, title="Portfolio Drawdown (%)"))

    volatility = bt[strategies].rolling(21).std() * np.sqrt(252) * 100

    chart(px.line(
        volatility, title="21-Day Annualized Volatility (%)"
    ))

    correlation = prices[CFG["tickers"]].pct_change(
        fill_method=None
    ).reindex(bt.index).corr()

    chart(px.imshow(
    correlation,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    title="Asset Return Correlation"
))

    chart(px.bar(
        D["risk"][["VaR_95_%", "CVaR_95_%"]],
        barmode="group",
        title="Historical 95% VaR and CVaR (%)"
    ))


# 6. SENTIMENT
with tabs[5]:

    st.subheader(f"{ticker} — Financial News Intelligence")

    daily = D["sentiment"].query("Ticker == @ticker").copy()

    daily = daily.loc[
        daily["Date"] >= D["news"]["Session_Date"].min()
    ]

    chart(px.line(
        daily, x="Date", y=["FinBERT", "VADER"],
        title="Daily Financial Sentiment"
    ))

    chart(px.bar(
        daily, x="Date", y="News_Count",
        title="Financial News Activity"
    ))

    mood = daily["Market_Mood"].value_counts().rename_axis(
        "Mood"
    ).reset_index(name="Sessions")

    chart(px.pie(
        mood, names="Mood", values="Sessions",
        hole=0.45, title="Historical Market Mood"
    ))

    st.subheader("Historical Financial Headlines")

    headlines = D["news"].query("Ticker == @ticker").sort_values(
        "Timestamp", ascending=False
    )

    st.dataframe(
        headlines[[
            "Timestamp", "Headline", "FinBERT", "VADER", "Confidence"
        ]].head(30),
        use_container_width=True, hide_index=True
    )


# 7. RECOMMENDATIONS
with tabs[6]:

    st.subheader("Explainable Historical Trading Signals")
    st.subheader("Historical Recommendation Hit-Rate")

    st.dataframe(
        D["recommendation_metrics"].round(4),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Historical backtest uses the default scoring weights. "
        "Interactive controls below adjust the allocation snapshot."
    )
    c1, c2, c3 = st.columns(3)

    a = c1.slider("Forecast weight", 0.0, 1.0, 0.50, 0.05)
    b = c2.slider("Sentiment weight", 0.0, 1.0, 0.25, 0.05)
    c = c3.slider("Risk penalty weight", 0.0, 1.0, 0.25, 0.05)

    threshold = st.slider(
        "Signal threshold", 0.0, 1.0, 0.25, 0.05
    )

    if a + b + c > 0:

        rec = build_recommendations(
            D["forecasts"], D["ablation"], D["sentiment"],
            weights, D["market"], D["rebalances"], CFG,
            horizon=horizon,
            coefficients=(a, b, c),
            threshold=threshold
        )

        chart(px.bar(
            rec, x="Ticker", y="Composite_Score", color="Signal",
            color_discrete_map={
                "BUY": "#16803C",
                "HOLD": "#64748B",
                "SELL": "#DC2626"
            },
            title="Composite Research Scores"
        ))

        st.dataframe(
            rec.round({
    col: 4 for col in rec.select_dtypes(include="number").columns
}), use_container_width=True, hide_index=True
        )

        st.download_button(
            "Export Historical Signals",
            rec.to_csv(index=False),
            file_name="historical_signals.csv",
            mime="text/csv"
        )

        st.caption(
            "Rebalancing alerts identify allocation deviations "
            "greater than five percentage points."
        )

    else:
        st.warning("Select at least one positive scoring weight.")

st.divider()

st.info(
    "Educational research simulation using historical data ending in "
    "December 2023. Not a live trading platform or investment advice. "
    "Historical performance does not guarantee future results."
)