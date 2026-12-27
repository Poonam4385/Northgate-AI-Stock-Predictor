import numpy as np
import pandas as pd

from src.recommend import normalized_rank


def evaluate_recommendations(
    forecasts, ablation, sentiment, cleaned, cfg, root,
    coefficients=(0.50, 0.25, 0.25),
    threshold=0.25, min_edge=0.001
):

    prices = cleaned.pivot(
        index="Date", columns="Ticker", values="Adj Close"
    ).sort_index()[cfg["tickers"]]

    # Risk estimates use information available on each signal date.
    volatility = (
        prices.pct_change(fill_method=None)
        .rolling(252, min_periods=252).std()
        * np.sqrt(252)
    )

    risk = volatility.stack().rename(
        "Historical_Volatility"
    ).reset_index()

    results, records = [], []

    coefficients = np.asarray(coefficients, dtype=float)
    coefficients /= coefficients.sum()

    for h in cfg["horizons"]:

        selected = (
            ablation.query(
                "Horizon == @h and Split == 'validation'"
            )
            .sort_values("Return_MAE").iloc[0]
        )

        sample = forecasts.loc[
            (forecasts["Horizon"] == h)
            & (forecasts["Split"] == "test")
            & (forecasts["Model"] == selected["Model"])
            & (forecasts["Condition"] == selected["Condition"])
        ].copy()

        sample = sample.merge(
            sentiment, on=["Date", "Ticker"],
            validate="one_to_one"
        ).merge(
            risk, on=["Date", "Ticker"],
            validate="one_to_one"
        )

        assert sample["Historical_Volatility"].notna().all()

        sample["Forecast_Score"] = (
            sample.groupby("Date")["Predicted_Return"]
            .transform(normalized_rank)
        )

        sample["Risk_Score"] = (
            sample.groupby("Date")["Historical_Volatility"]
            .transform(normalized_rank)
        )

        sample["Sentiment_Score"] = (
            0.75 * (sample["FinBERT"] + sample["VADER"]) / 2
            + 0.25 * (
                sample["Market_FinBERT"] + sample["Market_VADER"]
            ) / 2
        )

        sample["Composite_Score"] = (
            coefficients[0] * sample["Forecast_Score"]
            + coefficients[1] * sample["Sentiment_Score"]
            - coefficients[2] * sample["Risk_Score"]
        )

        edge = np.expm1(sample["Predicted_Return"])

        sample["Signal"] = np.select(
            [
                (sample["Composite_Score"] >= threshold)
                & (edge > min_edge),

                (sample["Composite_Score"] <= -threshold)
                & (edge < -min_edge)
            ],
            ["BUY", "SELL"],
            default="HOLD"
        )

        active = sample["Signal"] != "HOLD"

        correct = (
            ((sample["Signal"] == "BUY") & (sample["Actual_Return"] > 0))
            | ((sample["Signal"] == "SELL") & (sample["Actual_Return"] < 0))
        )

        buy_hold = sample["Actual_Return"] > 0

        hit_rate = correct[active].mean() * 100
        benchmark = buy_hold[active].mean() * 100

        results.append({
            "Horizon": h,
            "Model": selected["Model"],
            "Condition": selected["Condition"],
            "Samples": len(sample),
            "BUY": int((sample["Signal"] == "BUY").sum()),
            "HOLD": int((sample["Signal"] == "HOLD").sum()),
            "SELL": int((sample["Signal"] == "SELL").sum()),
            "Signal_Coverage_%": active.mean() * 100,
            "Recommendation_Hit_Rate_%": hit_rate,
            "Buy_Hold_Matched_Hit_Rate_%": benchmark,
            "Buy_Hold_All_Hit_Rate_%": buy_hold.mean() * 100,
            "Improvement_pp": hit_rate - benchmark
        })

        sample["Actionable"] = active
        sample["Correct"] = correct
        sample["Buy_Hold_Correct"] = buy_hold

        records.append(sample)

    metrics = pd.DataFrame(results)

    metrics.to_csv(
        root / "reports/recommendation_backtest_metrics.csv",
        index=False
    )

    pd.concat(records, ignore_index=True).to_parquet(
        root / "data/processed/recommendation_backtest.parquet",
        index=False
    )

    return metrics