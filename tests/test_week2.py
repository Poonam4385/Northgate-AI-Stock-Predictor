
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LinearRegression
from src.ingest import load_config
from src.models_ml import date_based_cv, evaluate_predictions
from src import financial_math as fm

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT)


@pytest.fixture(scope="module")
def data():
    return {
        "panel": pd.read_parquet(
            ROOT / "data/processed/feature_panel.parquet"
        ),
        "pred": pd.read_parquet(
            ROOT / "data/processed/ml_predictions.parquet"
        ),
        "metrics": pd.read_csv(ROOT / "reports/ml_metrics.csv"),
        "selection": pd.read_csv(
            ROOT / "reports/ml_model_selection.csv"
        ),
        "features": json.loads(
            (ROOT / "data/processed/feature_columns.json").read_text()
        )
    }


def test_financial_mathematics():

    p = np.array([100, 110, 88, 110], dtype=float)
    r = fm.simple_returns(p)

    np.testing.assert_allclose(r, [0.1, -0.2, 0.25])

    np.testing.assert_allclose(
        fm.log_returns(p), np.diff(np.log(p))
    )

    np.testing.assert_allclose(
        fm.drawdown(r), [0, -0.2, 0], atol=1e-10
    )


def test_gradient_descent():

    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 4))
    y = X @ np.array([0.1, -0.2, 0.3, 0.4]) + 0.05

    w, b, _ = fm.gradient_descent(X, y)

    expected = LinearRegression().fit(X, y).predict(X)

    np.testing.assert_allclose(X @ w + b, expected, atol=1e-6)


def test_purged_cross_validation(data):

    train = data["panel"].query(
        "Split == 'train' and Sequence_Eligible"
    ).reset_index(drop=True)

    for h in CFG["horizons"]:

        folds = date_based_cv(train, h)
        assert len(folds) == 5

        for tr, va in folds:

            assert (
                train.iloc[tr][f"Target_Date_{h}d"].max()
                < train.iloc[va]["Date"].min()
            )


def test_model_artifacts(data):

    for name in ["ridge", "random_forest", "xgboost", "svr"]:

        for h in CFG["horizons"]:

            artifact = joblib.load(
                ROOT / f"models/ml/{name}_{h}d.joblib"
            )

            assert artifact["features"] == data["features"]
            assert artifact["horizon"] == h

            prediction = artifact["model"].predict(
                data["panel"][data["features"]].head(5)
            )

            assert np.isfinite(prediction).all()


def test_prediction_integrity(data):

    pred = data["pred"]

    assert not pred.duplicated(
        ["Date", "Ticker", "Model", "Horizon", "Split"]
    ).any()

    assert np.isfinite(pred["Predicted_Return"]).all()

    np.testing.assert_allclose(
    pred["Predicted_Price"],
    pred["Price"] * np.exp(pred["Predicted_Return"]),
    rtol=1e-6,
    atol=1e-8
)

    for (_, _, split), group in pred.groupby(
        ["Model", "Horizon", "Split"]
    ):

        expected = data["panel"].loc[
            (data["panel"]["Split"] == split)
            & data["panel"]["Sequence_Eligible"]
        ]

        actual_keys = set(zip(group["Date"], group["Ticker"]))
        expected_keys = set(zip(expected["Date"], expected["Ticker"]))

        assert actual_keys == expected_keys


def test_metric_reproducibility(data):

    for row in data["metrics"].itertuples():

        name, h, split = row.Model, row.Horizon, row.Split

        g = data["pred"].query(
            "Model == @name and Horizon == @h and Split == @split"
        ).rename(columns={
            "Actual_Return": f"Target_Return_{h}d",
            "Actual_Price": f"Target_Price_{h}d"
        })

        calculated = evaluate_predictions(
            g, g["Predicted_Return"].to_numpy(), h
        )

        assert np.isclose(calculated["MAE"], row.MAE)
        assert np.isclose(calculated["RMSE"], row.RMSE)
        assert np.isclose(calculated["Return_MAE"], row.Return_MAE)


def test_validation_model_selection(data):

    for row in data["selection"].itertuples():

        h = row.Horizon

        validation = data["metrics"].query(
            "Horizon == @h and Split == 'validation' "
            "and Model != 'Naive Random Walk'"
        )

        best = validation.sort_values("Return_MAE").iloc[0]

        assert row.Model == best["Model"]


def test_prediction_intervals():

    intervals = pd.read_parquet(
        ROOT / "data/processed/ml_prediction_intervals.parquet"
    )

    assert (intervals["Lower_Price"] <= intervals["Upper_Price"]).all()

    assert np.isfinite(
        intervals[["Lower_Price", "Upper_Price"]].to_numpy()
    ).all()

    assert intervals["Covered"].equals(
        intervals["Actual_Price"].between(
            intervals["Lower_Price"], intervals["Upper_Price"]
        )
    )
