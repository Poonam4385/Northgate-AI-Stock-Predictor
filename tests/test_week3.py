import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
REPORTS = ROOT / "reports"


def test_dl_architectures():
    df = pd.read_csv(REPORTS / "dl_metrics.csv")

    assert set(df["Model"]) == {
        "LSTM", "GRU", "BiLSTM", "Transformer"
    }

    assert set(df["Horizon"]) == {1, 5}
    assert set(df["Split"]) == {"validation", "test"}
    assert len(df) == 16
    assert np.isfinite(df[["MAE", "RMSE", "Return_MAE"]]).all().all()


def test_dl_prediction_integrity():
    df = pd.read_parquet(DATA / "dl_predictions.parquet")

    assert df["Predicted_Price"].gt(0).all()
    assert not df.duplicated(
        ["Date", "Ticker", "Model", "Horizon", "Split"]
    ).any()

    np.testing.assert_allclose(
        df["Predicted_Price"],
        df["Price"] * np.exp(df["Predicted_Return"]),
        rtol=1e-6, atol=1e-8
    )


def test_common_evaluation_samples():
    ml = pd.read_parquet(DATA / "ml_predictions.parquet")
    dl = pd.read_parquet(DATA / "dl_predictions.parquet")

    keys = ["Ticker", "Date", "Horizon", "Split"]

    reference = (
        ml.query("Model == 'Naive Random Walk'")[keys]
        .sort_values(keys).reset_index(drop=True)
    )

    for _, group in dl.groupby("Model"):
        actual = group[keys].sort_values(keys).reset_index(drop=True)

        pd.testing.assert_frame_equal(
            reference, actual, check_dtype=False
        )


def test_sentiment_scores():
    df = pd.read_parquet(DATA / "news_scored.parquet")

    for column in ["FinBERT", "VADER"]:
        assert df[column].between(-1, 1).all()

    np.testing.assert_allclose(
        df[["Positive", "Negative", "Neutral"]].sum(axis=1),
        1, atol=1e-6
    )


def test_daily_sentiment():
    df = pd.read_parquet(DATA / "sentiment_daily.parquet")

    assert not df.duplicated(["Date", "Ticker"]).any()

    assert (
        df["News_Available"] == df["News_Count"].gt(0)
    ).all()

    assert set(df["Market_Mood"]).issubset({
        "Bullish", "Bearish", "Neutral", "No News"
    })


def test_sentiment_features():
    df = pd.read_parquet(DATA / "sentiment_daily.parquet")

    columns = json.loads(
        (DATA / "sentiment_columns.json").read_text()
    )

    assert len(columns) == 12
    assert np.isfinite(df[columns].to_numpy()).all()


def test_ablation_sample_integrity():
    df = pd.read_parquet(
        DATA / "sentiment_ablation_predictions.parquet"
    )

    keys = ["Date", "Ticker", "Model", "Horizon", "Split"]

    base = df.query(
        "Condition == 'Without Sentiment'"
    )[keys].sort_values(keys).reset_index(drop=True)

    augmented = df.query(
        "Condition == 'With Sentiment'"
    )[keys].sort_values(keys).reset_index(drop=True)

    pd.testing.assert_frame_equal(base, augmented)


def test_ablation_metrics():
    df = pd.read_csv(REPORTS / "sentiment_ablation_impact.csv")

    assert len(df) == 4

    np.testing.assert_allclose(
        df["MAE_Improvement_%"],
        100 * (1 - df["MAE_Sentiment"] / df["MAE_Base"]),
        atol=1e-8
    )

    np.testing.assert_allclose(
        df["Direction_Improvement_pp"],
        df["Directional_Accuracy_%_Sentiment"]
        - df["Directional_Accuracy_%_Base"],
        atol=1e-8
    )