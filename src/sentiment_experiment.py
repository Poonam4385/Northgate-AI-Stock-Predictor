import random
import joblib
import torch
import numpy as np
import pandas as pd

from sklearn.base import clone

from src.models_ml import evaluate_predictions

from src.models_dl import (
    TransformerModel,
    prepare_dl_data,
    make_loader,
    train_network,
    predict_network
)


def run_sentiment_experiment(panel, features, daily, sent_features, cfg, root):

    seed = cfg["seed"]
    length = cfg["sequence_length"]

    start = daily.loc[
        daily["Market_News_Count"] > 0, "Date"
    ].min()

    study = (
        panel.loc[panel["Date"] >= start]
        .merge(daily, on=["Date", "Ticker"],
               how="left", validate="one_to_one")
        .sort_values(["Ticker", "Date"])
        .reset_index(drop=True)
    )

    study["Sequence_Eligible"] = (
        study.groupby(["Ticker", "Split"])
        .cumcount().ge(length - 1)
    )

    assert study[sent_features].notna().all().all()

    eligible = study.loc[study["Sequence_Eligible"]]

    output = root / "models/sentiment"
    output.mkdir(parents=True, exist_ok=True)

    metrics, forecasts = [], []

    def record(frame, pred, model, horizon, split, condition):

        pred = np.asarray(pred).reshape(-1)

        metrics.append({
            "Model": model,
            "Horizon": horizon,
            "Split": split,
            "Condition": condition,
            "Samples": len(frame),
            **evaluate_predictions(frame, pred, horizon)
        })

        forecasts.append(pd.DataFrame({
            "Date": frame["Date"].to_numpy(),
            "Ticker": frame["Ticker"].to_numpy(),
            "Price": frame["Price"].to_numpy(),
            "Target_Date": frame[f"Target_Date_{horizon}d"].to_numpy(),
            "Actual_Return": frame[f"Target_Return_{horizon}d"].to_numpy(),
            "Predicted_Return": pred,
            "Actual_Price": frame[f"Target_Price_{horizon}d"].to_numpy(),
            "Predicted_Price": frame["Price"].to_numpy() * np.exp(pred),
            "Model": model,
            "Horizon": horizon,
            "Split": split,
            "Condition": condition
        }))

    artifact = joblib.load(
        root / "models/ml/random_forest_1d.joblib"
    )

    for condition, columns, suffix in [
        ("Without Sentiment", features, "base"),
        ("With Sentiment", features + sent_features, "augmented")
    ]:

        print(f"\nExperiment: {condition}")

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # 1-day Random Forest
        train = eligible.query("Split == 'train'")

        rf = clone(artifact["model"])

        rf.fit(
            train[columns],
            train["Target_Return_1d"]
        )

        for split in ["validation", "test"]:

            frame = eligible.query("Split == @split")

            record(
                frame, rf.predict(frame[columns]),
                "Random Forest", 1, split, condition
            )

        joblib.dump(
            {"model": rf, "features": columns},
            output / f"random_forest_{suffix}.joblib"
        )

        # 5-day Transformer: same multi-horizon architecture
        data, scaler, target_scaler = prepare_dl_data(
            study, columns, cfg
        )

        loaders = {
            split: make_loader(data[split])
            for split in ["train", "validation", "test"]
        }

        model = TransformerModel(
            len(columns),
            len(cfg["horizons"]),
            length=length
        )

        model, history = train_network(
            model, loaders, epochs=20, patience=4
        )

        h_idx = list(cfg["horizons"]).index(5)

        for split in ["validation", "test"]:

            pred = predict_network(
                model, loaders[split], target_scaler
            )[:, h_idx]

            meta = data[split][2]

            frame = meta[["Date", "Ticker", "Split"]].merge(
                study,
                on=["Date", "Ticker", "Split"],
                validate="one_to_one"
            )

            record(
                frame, pred, "Transformer",
                5, split, condition
            )

        torch.save(
            model.state_dict(),
            output / f"transformer_{suffix}.pt"
        )

        joblib.dump(
            {
                "features": columns,
                "scaler": scaler,
                "target_scaler": target_scaler
            },
            output / f"transformer_{suffix}_preprocessors.joblib"
        )

    metrics = pd.DataFrame(metrics)
    predictions = pd.concat(forecasts, ignore_index=True)

    keys = ["Date", "Ticker", "Model", "Horizon", "Split"]

    base_keys = predictions.loc[
        predictions["Condition"] == "Without Sentiment", keys
    ].sort_values(keys).reset_index(drop=True)

    augmented_keys = predictions.loc[
        predictions["Condition"] == "With Sentiment", keys
    ].sort_values(keys).reset_index(drop=True)

    pd.testing.assert_frame_equal(base_keys, augmented_keys)

    comparison_keys = ["Model", "Horizon", "Split"]

    base = metrics.query(
        "Condition == 'Without Sentiment'"
    ).drop(columns="Condition")

    augmented = metrics.query(
        "Condition == 'With Sentiment'"
    ).drop(columns="Condition")

    impact = base.merge(
        augmented,
        on=comparison_keys,
        suffixes=("_Base", "_Sentiment"),
        validate="one_to_one"
    )

    impact["MAE_Improvement_%"] = 100 * (
        1 - impact["MAE_Sentiment"] / impact["MAE_Base"]
    )

    impact["Return_MAE_Improvement_%"] = 100 * (
        1 - impact["Return_MAE_Sentiment"] / impact["Return_MAE_Base"]
    )

    impact["Direction_Improvement_pp"] = (
        impact["Directional_Accuracy_%_Sentiment"]
        - impact["Directional_Accuracy_%_Base"]
    )

    metrics.to_csv(
        root / "reports/sentiment_ablation_metrics.csv",
        index=False
    )

    impact.to_csv(
        root / "reports/sentiment_ablation_impact.csv",
        index=False
    )

    predictions.to_parquet(
        root / "data/processed/sentiment_ablation_predictions.parquet",
        index=False
    )

    return metrics, predictions, impact