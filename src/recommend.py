import numpy as np
import pandas as pd


def normalized_rank(values):
    n = len(values)
    return 2 * (values.rank(method="average") - 1) / max(n - 1, 1) - 1


def build_recommendations(
    forecasts, ablation, sentiment, weights,
    cleaned, rebalances, cfg, horizon=1,
    coefficients=(0.50, 0.25, 0.25),
    threshold=0.25, min_edge=0.001, drift_limit=0.05
):

    coefficients = np.asarray(coefficients, dtype=float)

    if (coefficients < 0).any() or coefficients.sum() <= 0:
        raise ValueError("Invalid scoring weights.")

    coefficients /= coefficients.sum()

    selected = (
        ablation.query("Horizon == @horizon and Split == 'validation'")
        .sort_values("Return_MAE").iloc[0]
    )

    source = forecasts.loc[
        (forecasts["Horizon"] == horizon)
        & (forecasts["Split"] == "test")
        & (forecasts["Model"] == selected["Model"])
        & (forecasts["Condition"] == selected["Condition"])
    ]

    date = source["Date"].max()

    df = source.loc[source["Date"] == date, [
        "Ticker", "Date", "Predicted_Return"
    ]].merge(
        sentiment, on=["Ticker", "Date"],
        validate="one_to_one"
    ).merge(
        weights[["Ticker", "Max_Sharpe", "Annual_Volatility_%"]],
        on="Ticker", validate="one_to_one"
    )

    assert len(df) == len(cfg["tickers"])

    df["Forecast_Return_%"] = (
        np.expm1(df["Predicted_Return"]) * 100
    )

    df["Forecast_Score"] = normalized_rank(df["Predicted_Return"])

    df["Sentiment_Score"] = (
        0.75 * (df["FinBERT"] + df["VADER"]) / 2
        + 0.25 * (df["Market_FinBERT"] + df["Market_VADER"]) / 2
    )

    df["Risk_Score"] = normalized_rank(df["Annual_Volatility_%"])

    df["Composite_Score"] = (
        coefficients[0] * df["Forecast_Score"]
        + coefficients[1] * df["Sentiment_Score"]
        - coefficients[2] * df["Risk_Score"]
    )

    edge = np.expm1(df["Predicted_Return"])

    df["Signal"] = np.select(
        [
            (df["Composite_Score"] >= threshold) & (edge > min_edge),
            (df["Composite_Score"] <= -threshold) & (edge < -min_edge)
        ],
        ["BUY", "SELL"],
        default="HOLD"
    )

    # Reconstruct drifted historical portfolio holdings.
    trades = rebalances.loc[
        (rebalances["Strategy"] == "Max_Sharpe")
        & (rebalances["Date"] <= date)
    ]

    last = trades["Date"].max()

    old = trades.loc[
        trades["Date"] == last
    ].set_index("Ticker")["Weight"]

    prices = cleaned.pivot(
        index="Date", columns="Ticker", values="Adj Close"
    )

    current = old * (
        prices.loc[date, old.index] / prices.loc[last, old.index]
    )

    current /= current.sum()

    df["Current_Weight_%"] = df["Ticker"].map(current) * 100
    df["Target_Weight_%"] = df["Max_Sharpe"] * 100

    df["Drift_pp"] = (
        df["Target_Weight_%"] - df["Current_Weight_%"]
    )

    df["Rebalance_Alert"] = df["Drift_pp"].abs() > drift_limit * 100
    df["Rebalance_Action"] = np.select(
        [
            df["Drift_pp"] > drift_limit * 100,
            df["Drift_pp"] < -drift_limit * 100
        ],
        ["INCREASE", "REDUCE"],
        default="HOLD"
    )
    df["Model"] = selected["Model"]
    df["Condition"] = selected["Condition"]
    df["Horizon"] = horizon

    columns = [
        "Date", "Ticker", "Model", "Condition", "Horizon",
        "Forecast_Return_%", "Forecast_Score", "Sentiment_Score",
        "Risk_Score", "Composite_Score", "Signal",
        "Annual_Volatility_%", "News_Count", "Market_Mood",
        "Current_Weight_%", "Target_Weight_%",
        "Drift_pp", "Rebalance_Alert", "Rebalance_Action"
    ]

    return df[columns].sort_values(
        "Composite_Score", ascending=False
    ).reset_index(drop=True)