import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    mean_absolute_percentage_error, r2_score
)
from xgboost import XGBRegressor


def model_registry(seed):

    jobs = min(4, os.cpu_count() or 1)

    return {
        "Ridge": (
            Ridge(),
            {"alpha": [1, 10, 50]}
        ),

        "Random Forest": (
            RandomForestRegressor(
                random_state=seed, n_jobs=jobs,
                max_features=0.5, max_samples=0.75
            ),
            [
                {"n_estimators": [80], "max_depth": [8],
                 "min_samples_leaf": [5]},
                {"n_estimators": [120], "max_depth": [12],
                 "min_samples_leaf": [10]}
            ]
        ),

        "XGBoost": (
            XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                random_state=seed, n_jobs=jobs
            ),
            [
                {"n_estimators": [120], "max_depth": [3],
                 "learning_rate": [0.05]},
                {"n_estimators": [180], "max_depth": [4],
                 "learning_rate": [0.03]}
            ]
        ),

        "SVR": (
            SVR(kernel="rbf", cache_size=512),
            [
                {"C": [0.5], "epsilon": [0.1]},
                {"C": [1.0], "epsilon": [0.2]}
            ]
        )
    }


def date_based_cv(train, horizon, n_splits=5):

    dates = np.sort(train["Date"].unique())
    target_date = f"Target_Date_{horizon}d"

    folds = []

    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(dates):

        validation_start = dates[va[0]]

        tr_idx = np.flatnonzero(
            train["Date"].isin(dates[tr])
            & (train[target_date] < validation_start)
        )

        va_idx = np.flatnonzero(
            train["Date"].isin(dates[va])
        )

        assert train.iloc[tr_idx][target_date].max() < validation_start

        folds.append((tr_idx, va_idx))

    return folds


def evaluate_predictions(frame, pred, horizon):

    actual_return = frame[f"Target_Return_{horizon}d"].to_numpy()
    actual_price = frame[f"Target_Price_{horizon}d"].to_numpy()

    pred = np.asarray(pred).reshape(-1)
    predicted_price = frame["Price"].to_numpy() * np.exp(pred)

    directional = (
        np.mean(np.sign(pred) == np.sign(actual_return)) * 100
        if np.any(pred != 0) else np.nan
    )

    return {
        "RMSE": np.sqrt(mean_squared_error(actual_price, predicted_price)),
        "MAE": mean_absolute_error(actual_price, predicted_price),
        "MAPE_%": mean_absolute_percentage_error(
            actual_price, predicted_price
        ) * 100,
        "R2": r2_score(actual_price, predicted_price),
        "Return_MAE": mean_absolute_error(actual_return, pred),
        "Return_R2": r2_score(actual_return, pred),
        "Directional_Accuracy_%": directional
    }


def train_ml_models(panel, features, cfg, root):

    # Identical eligible samples for later ML–DL comparison
    data = panel.loc[panel["Sequence_Eligible"]].copy()

    train = data.query("Split == 'train'").reset_index(drop=True)
    validation = data.query("Split == 'validation'").copy()
    test = data.query("Split == 'test'").copy()

    model_dir = root / "models/ml"
    model_dir.mkdir(parents=True, exist_ok=True)

    results, predictions, tuning = [], [], []

    for horizon in cfg["horizons"]:

        target = f"Target_Return_{horizon}d"
        folds = date_based_cv(train, horizon)

        majority = 1 if (train[target] > 0).mean() >= 0.5 else -1

        def record(name, frame, pred, split):

            metrics = evaluate_predictions(frame, pred, horizon)

            metrics.update({
                "Model": name,
                "Horizon": horizon,
                "Split": split,
                "Majority_Direction_%": (
                    np.sign(frame[target]) == majority
                ).mean() * 100
            })

            results.append(metrics)

            out = frame[["Date", "Ticker", "Price"]].copy()

            out["Target_Date"] = frame[f"Target_Date_{horizon}d"]
            out["Actual_Return"] = frame[target]
            out["Predicted_Return"] = pred
            out["Actual_Price"] = frame[f"Target_Price_{horizon}d"]
            out["Predicted_Price"] = out["Price"] * np.exp(pred)
            out["Model"] = name
            out["Horizon"] = horizon
            out["Split"] = split

            predictions.append(out)

        # Naive random-walk benchmark
        for split, frame in [
            ("validation", validation), ("test", test)
        ]:
            record(
                "Naive Random Walk", frame,
                np.zeros(len(frame)), split
            )

        for name, (model, grid) in model_registry(cfg["seed"]).items():

            print(f"Training {name} | Horizon: {horizon} day(s)",
                  flush=True)

            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", model)
            ])

            estimator = TransformedTargetRegressor(
                regressor=pipe,
                transformer=StandardScaler()
            )

            grids = grid if isinstance(grid, list) else [grid]

            params = [
                {f"regressor__model__{k}": v for k, v in g.items()}
                for g in grids
            ]

            search = GridSearchCV(
                estimator,
                param_grid=params,
                scoring="neg_mean_absolute_error",
                cv=folds,
                n_jobs=1,
                refit=True,
                error_score="raise"
            )

            search.fit(train[features], train[target])

            best = search.best_estimator_

            tuning.append({
                "Model": name,
                "Horizon": horizon,
                "CV_Return_MAE": -search.best_score_,
                "Best_Parameters": str(search.best_params_)
            })

            filename = name.lower().replace(" ", "_")

            joblib.dump(
                {"model": best, "features": features,
                 "horizon": horizon},
                model_dir / f"{filename}_{horizon}d.joblib"
            )

            for split, frame in [
                ("validation", validation), ("test", test)
            ]:
                record(
                    name, frame,
                    best.predict(frame[features]), split
                )

            print(f"Completed {name} | {horizon}d", flush=True)

    metrics = pd.DataFrame(results)
    preds = pd.concat(predictions, ignore_index=True)
    cv_results = pd.DataFrame(tuning)

    # Select models using validation results, not test results
    selection = (
        metrics.query("Split == 'validation' and Model != 'Naive Random Walk'")
        .sort_values("Return_MAE")
        .groupby("Horizon", as_index=False)
        .first()
    )

    metrics.to_csv(root / "reports/ml_metrics.csv", index=False)
    cv_results.to_csv(root / "reports/ml_hyperparameters.csv", index=False)
    selection.to_csv(root / "reports/ml_model_selection.csv", index=False)

    preds.to_parquet(
        root / "data/processed/ml_predictions.parquet",
        index=False
    )

    return metrics, preds, cv_results, selection