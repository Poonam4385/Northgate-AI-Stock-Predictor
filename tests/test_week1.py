from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from src.ingest import load_config
from src.clean import trading_calendar
from src.features import make_sequences


ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT)


@pytest.fixture(scope="module")
def datasets():

    return {
        "market": pd.read_parquet(
            ROOT / "data/processed/market_cleaned.parquet"
        ),
        "macro": pd.read_parquet(
            ROOT / "data/raw/macro_data.parquet"
        ),
        "news": pd.read_parquet(
            ROOT / "data/processed/news_aligned.parquet"
        ),
        "panel": pd.read_parquet(
            ROOT / "data/processed/feature_panel.parquet"
        ),
        "features": json.loads(
            (ROOT / "data/processed/feature_columns.json").read_text()
        )
    }


def test_market_integrity(datasets):

    df = datasets["market"]

    assert not df.duplicated(["Ticker", "Date"]).any()
    assert df[["Open", "High", "Low", "Close", "Adj Close"]].notna().all().all()

    for _, g in df.groupby("Ticker"):
        assert set(g["Date"]) == set(trading_calendar(CFG).index)


def test_macro_integrity(datasets):

    df = datasets["macro"]

    assert set(df["Series"]) == set(CFG["macro_series"])
    assert not df.duplicated(["Series", "Observation_Date"]).any()
    assert (df["Release_Date"] >= df["Observation_Date"]).all()


def test_news_alignment(datasets):

    df = datasets["news"]

    assert set(CFG["tickers"]).issubset(set(df["Ticker"]))

    closes = df["Session_Date"].map(
        trading_calendar(CFG)["market_close"]
    )

    assert closes.notna().all()
    assert (df["Timestamp"] < closes).all()

    date_only = df["Possible_Date_Only"]

    assert (
        df.loc[date_only, "Session_Date"]
        > df.loc[date_only, "Timestamp"].dt.tz_localize(None).dt.normalize()
    ).all()


def test_feature_integrity(datasets):

    panel = datasets["panel"]
    features = datasets["features"]

    assert not panel.duplicated(["Ticker", "Date"]).any()
    assert set(panel["Ticker"]) == set(CFG["tickers"])
    assert len(features) == 58
    assert np.isfinite(panel[features].to_numpy()).all()
    assert not any(f.startswith("Target_") for f in features)


def test_forecasting_targets(datasets):

    panel = datasets["panel"]

    for h in CFG["horizons"]:

        assert (panel[f"Target_Date_{h}d"] > panel["Date"]).all()

        np.testing.assert_allclose(
            panel[f"Target_Return_{h}d"],
            np.log(panel[f"Target_Price_{h}d"] / panel["Price"]),
            atol=1e-7
        )


def test_chronological_splits(datasets):

    panel = datasets["panel"]
    h = max(CFG["horizons"])

    train = panel.query("Split == 'train'")
    val = panel.query("Split == 'validation'")
    test = panel.query("Split == 'test'")

    assert train[f"Target_Date_{h}d"].max() < val["Date"].min()
    assert val[f"Target_Date_{h}d"].max() < test["Date"].min()


def test_macro_point_in_time(datasets):

    panel = datasets["panel"]
    macro = datasets["macro"]

    sample = panel.drop_duplicates("Date").sample(
        20, random_state=42
    )

    for _, row in sample.iterrows():

        for series in CFG["macro_series"]:

            known = macro.loc[
                (macro["Series"] == series)
                & (macro["Release_Date"] < row["Date"])
            ].sort_values(["Release_Date", "Observation_Date"])

            assert not known.empty
            assert np.isclose(row[series], known.iloc[-1]["Value"])


def test_sequence_generation(datasets):

    sample = datasets["panel"].query(
        "Ticker == 'AAPL' and Split == 'train'"
    )

    length = CFG["sequence_length"]

    X, y, meta = make_sequences(
        sample, datasets["features"], horizon=1, length=length
    )

    assert X.shape == (
        len(sample) - length + 1,
        length,
        len(datasets["features"])
    )

    assert len(X) == len(y) == len(meta)
    assert np.isfinite(X).all()