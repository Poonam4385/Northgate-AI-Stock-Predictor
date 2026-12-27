import os
import copy
import random
import joblib
import numpy as np
import pandas as pd

import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from src.features import make_sequences
from src.models_ml import evaluate_predictions


# Recurrent sequence models
class RecurrentModel(nn.Module):

    def __init__(self, architecture, inputs, outputs, hidden=32):
        super().__init__()

        self.architecture = architecture
        self.bidirectional = architecture == "BiLSTM"

        cell = nn.GRU if architecture == "GRU" else nn.LSTM

        self.rnn = cell(
            inputs, hidden,
            batch_first=True,
            bidirectional=self.bidirectional
        )

        width = hidden * (2 if self.bidirectional else 1)

        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Dropout(0.15),
            nn.Linear(width, outputs)
        )

    def forward(self, x):

        _, state = self.rnn(x)

        h = state[0] if isinstance(state, tuple) else state

        if self.bidirectional:
            h = torch.cat([h[-2], h[-1]], dim=1)
        else:
            h = h[-1]

        return self.head(h)


# Transformer with sinusoidal positional encoding
class TransformerModel(nn.Module):

    def __init__(self, inputs, outputs, length=60, hidden=32):
        super().__init__()

        self.projection = nn.Linear(inputs, hidden)

        position = torch.arange(length).unsqueeze(1)

        frequency = torch.exp(
            torch.arange(0, hidden, 2)
            * (-np.log(10000.0) / hidden)
        )

        encoding = torch.zeros(length, hidden)

        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency)

        self.register_buffer("position", encoding.unsqueeze(0))

        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=64,
            dropout=0.10,
            batch_first=True,
            norm_first=True
        )

        self.encoder = nn.TransformerEncoder(
            layer, num_layers=2,
            enable_nested_tensor=False
        )

        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(0.15),
            nn.Linear(hidden, outputs)
        )

    def forward(self, x):

        x = self.projection(x) + self.position[:, :x.size(1)]
        x = self.encoder(x)

        return self.head(x[:, -1])


# Training-only preprocessing and sequence preparation
def prepare_dl_data(panel, features, cfg):

    train = panel.query("Split == 'train'")

    scaler = StandardScaler().fit(train[features])

    targets = [
        f"Target_Return_{h}d" for h in cfg["horizons"]
    ]

    target_scaler = StandardScaler().fit(
        train.loc[train["Sequence_Eligible"], targets]
    )

    scaled = panel.copy()
    scaled[features] = scaler.transform(
        panel[features]
    ).astype(np.float32)

    datasets = {}

    for split in ["train", "validation", "test"]:

        subset = scaled.loc[scaled["Split"] == split]

        X, _, meta = make_sequences(
            subset, features,
            horizon=1,
            length=cfg["sequence_length"]
        )

        meta = meta.merge(
            panel,
            on=["Ticker", "Date", "Split"],
            validate="one_to_one"
        )

        order = meta.sort_values(["Date", "Ticker"]).index.to_numpy()

        meta = meta.iloc[order].reset_index(drop=True)
        X = X[order]

        y = target_scaler.transform(
            meta[targets]
        ).astype(np.float32)

        assert meta["Sequence_Eligible"].all()

        datasets[split] = (X, y, meta)

    return datasets, scaler, target_scaler


def make_loader(dataset, batch_size=256):

    X, y, _ = dataset

    return DataLoader(
        TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(y)
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )


# Early-stopping training pipeline
def train_network(model, loaders, epochs=20, patience=4):

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=2
    )

    criterion = nn.SmoothL1Loss()

    best_loss = float("inf")
    best_state = None
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):

        model.train()
        total = 0

        for X, y in loaders["train"]:

            optimizer.zero_grad()

            loss = criterion(model(X), y)
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            total += loss.item() * len(X)

        train_loss = total / len(loaders["train"].dataset)

        model.eval()
        total = 0

        with torch.inference_mode():

            for X, y in loaders["validation"]:
                total += criterion(model(X), y).item() * len(X)

        val_loss = total / len(loaders["validation"].dataset)

        scheduler.step(val_loss)

        history.append({
            "Epoch": epoch,
            "Train_Loss": train_loss,
            "Validation_Loss": val_loss
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Train: {train_loss:.5f} | Val: {val_loss:.5f}",
            flush=True
        )

        if val_loss < best_loss - 1e-5:

            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0

        else:
            stale += 1

        if stale >= patience:
            print("Early stopping activated.", flush=True)
            break

    model.load_state_dict(best_state)

    return model, pd.DataFrame(history)


def predict_network(model, loader, target_scaler):

    model.eval()
    outputs = []

    with torch.inference_mode():

        for X, _ in loader:
            outputs.append(model(X).numpy())

    return target_scaler.inverse_transform(
        np.concatenate(outputs)
    )


# Full benchmark pipeline
def train_dl_models(panel, features, cfg, root):

    seed = cfg["seed"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.set_num_threads(min(4, os.cpu_count() or 1))

    datasets, scaler, target_scaler = prepare_dl_data(
        panel, features, cfg
    )

    loaders = {
        split: make_loader(dataset)
        for split, dataset in datasets.items()
    }

    model_dir = root / "models/dl"
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {"scaler": scaler, "target_scaler": target_scaler,
         "features": features},
        model_dir / "preprocessors.joblib"
    )

    results, predictions, histories = [], [], []

    for name in ["LSTM", "GRU", "BiLSTM", "Transformer"]:

        print(f"\\nTraining {name}", flush=True)

        torch.manual_seed(seed)

        if name == "Transformer":

            model = TransformerModel(
                len(features), len(cfg["horizons"]),
                cfg["sequence_length"]
            )
        else:

            model = RecurrentModel(
                name, len(features), len(cfg["horizons"])
            )

        model, history = train_network(model, loaders)

        history["Model"] = name
        histories.append(history)

        torch.save(
            {
                "state_dict": model.state_dict(),
                "architecture": name,
                "inputs": len(features),
                "horizons": cfg["horizons"],
                "length": cfg["sequence_length"]
            },
            model_dir / f"{name.lower()}.pt"
        )

        for split in ["validation", "test"]:

            frame = datasets[split][2]

            forecasts = predict_network(
                model, loaders[split], target_scaler
            )

            for j, h in enumerate(cfg["horizons"]):

                pred = forecasts[:, j].astype(float)

                metrics = evaluate_predictions(frame, pred, h)

                metrics.update({
                    "Model": name,
                    "Horizon": h,
                    "Split": split
                })

                results.append(metrics)

                out = frame[["Date", "Ticker", "Price"]].copy()

                out["Target_Date"] = frame[f"Target_Date_{h}d"]
                out["Actual_Return"] = frame[f"Target_Return_{h}d"]
                out["Actual_Price"] = frame[f"Target_Price_{h}d"]
                out["Predicted_Return"] = pred
                out["Predicted_Price"] = out["Price"] * np.exp(pred)

                out["Model"] = name
                out["Horizon"] = h
                out["Split"] = split

                predictions.append(out)

    metrics = pd.DataFrame(results)
    predictions = pd.concat(predictions, ignore_index=True)
    history = pd.concat(histories, ignore_index=True)

    metrics.to_csv(root / "reports/dl_metrics.csv", index=False)
    history.to_csv(root / "reports/dl_training_history.csv", index=False)

    predictions.to_parquet(
        root / "data/processed/dl_predictions.parquet",
        index=False
    )

    return metrics, predictions, history