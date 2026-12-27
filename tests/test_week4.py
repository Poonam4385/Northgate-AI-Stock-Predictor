from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
REPORTS = ROOT / "reports"

STRATEGIES = ["Max_Sharpe", "Min_Variance", "Equal_Weight", "Benchmark"]


def test_portfolio_constraints():

    weights = pd.read_csv(REPORTS / "portfolio_weights.csv")

    for strategy in STRATEGIES[:3]:

        assert weights[strategy].between(-1e-6, 0.300001).all()

        np.testing.assert_allclose(
            weights[strategy].sum(), 1, atol=1e-6
        )

    trades = pd.read_csv(REPORTS / "portfolio_rebalances.csv")

    assert trades["Weight"].between(-1e-6, 0.300001).all()

    np.testing.assert_allclose(
        trades.groupby(["Date", "Strategy"])["Weight"].sum(),
        1, atol=1e-6
    )


def test_monte_carlo_frontier():

    mc = pd.read_parquet(DATA / "portfolio_monte_carlo.parquet")
    frontier = pd.read_csv(REPORTS / "portfolio_frontier.csv")

    assert len(mc) == 20000
    assert mc["Volatility"].gt(0).all()
    assert np.isfinite(mc.to_numpy()).all()
    assert len(frontier) == 30

    np.testing.assert_allclose(
        mc["Sharpe"],
        (mc["Expected_Return"] - 0.04) / mc["Volatility"]
    )


def test_backtest_chronology():

    bt = pd.read_parquet(DATA / "portfolio_backtest.parquet")
    market = pd.read_parquet(DATA / "market_cleaned.parquet")

    dates = pd.DatetimeIndex(
        market["Date"].drop_duplicates().sort_values()
    )

    assert bt["Date"].is_monotonic_increasing
    assert not bt["Date"].duplicated().any()
    assert (bt["Date"] > bt["Signal_Date"]).all()

    np.testing.assert_array_equal(
        dates.get_indexer(bt["Date"]),
        dates.get_indexer(bt["Signal_Date"]) + 1
    )


def test_nav_reconstruction():

    bt = pd.read_parquet(DATA / "portfolio_backtest.parquet")

    for strategy in STRATEGIES:

        np.testing.assert_allclose(
            bt[f"NAV_{strategy}"],
            (1 + bt[strategy]).cumprod(),
            rtol=1e-9
        )


def test_risk_metrics():

    metrics = pd.read_csv(
        REPORTS / "portfolio_backtest_metrics.csv",
        index_col=0
    )

    assert set(metrics.index) == set(STRATEGIES)
    assert metrics["Annual_Volatility_%"].gt(0).all()

    assert (
        metrics["Sharpe_CI_Lower"]
        <= metrics["Sharpe_CI_Upper"]
    ).all()

    assert (
        metrics["CVaR_95_%"] <= metrics["VaR_95_%"]
    ).all()


def test_recommendation_integrity():

    df = pd.read_csv(REPORTS / "stock_recommendations.csv")

    assert len(df) == 20
    assert set(df["Horizon"]) == {1, 5}
    assert not df.duplicated(["Ticker", "Horizon"]).any()

    assert df["Composite_Score"].between(-1, 1).all()

    expected = np.select([
        (df["Composite_Score"] >= 0.25)
        & (df["Forecast_Return_%"] > 0.1),

        (df["Composite_Score"] <= -0.25)
        & (df["Forecast_Return_%"] < -0.1)
    ], ["BUY", "SELL"], default="HOLD")

    np.testing.assert_array_equal(df["Signal"], expected)


def test_rebalancing_alerts():

    df = pd.read_csv(REPORTS / "stock_recommendations.csv")

    np.testing.assert_allclose(
        df["Drift_pp"],
        df["Target_Weight_%"] - df["Current_Weight_%"],
        atol=1e-8
    )

    assert (
        df["Rebalance_Alert"] == df["Drift_pp"].abs().gt(5)
    ).all()


def test_dashboard_startup():

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(ROOT / "dashboard/app.py"),
        default_timeout=120
    ).run()

    assert len(app.exception) == 0, [
        e.message for e in app.exception
    ]


def test_recommendation_backtest():

    metrics = pd.read_csv(
        REPORTS / "recommendation_backtest_metrics.csv"
    )

    df = pd.read_parquet(
        DATA / "recommendation_backtest.parquet"
    )

    assert set(metrics["Horizon"]) == {1, 5}

    for _, row in metrics.iterrows():

        sample = df.loc[df["Horizon"] == row["Horizon"]]

        active = sample["Actionable"].astype(bool)

        assert len(sample) == row["Samples"]

        np.testing.assert_allclose(
            active.mean() * 100,
            row["Signal_Coverage_%"]
        )

        np.testing.assert_allclose(
            sample.loc[active, "Correct"].mean() * 100,
            row["Recommendation_Hit_Rate_%"]
        )

        np.testing.assert_allclose(
            sample.loc[active, "Buy_Hold_Correct"].mean() * 100,
            row["Buy_Hold_Matched_Hit_Rate_%"]
        )
