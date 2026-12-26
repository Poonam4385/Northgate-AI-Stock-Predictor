import json
import numpy as np
import pandas as pd


SECTORS = {
    "AAPL": "XLK", "MSFT": "XLK", "NVDA": "XLK",
    "JPM": "XLF", "XOM": "XLE", "JNJ": "XLV",
    "PG": "XLP", "KO": "XLP", "CAT": "XLI",
    "HD": "XLY"
}


# Point-in-time macroeconomic alignment
def align_macro(macro, dates, cfg):

    daily = pd.DataFrame({
        "Date": pd.DatetimeIndex(dates).astype("datetime64[ns]")
    })

    for series in cfg["macro_series"]:

        m = macro.loc[macro["Series"] == series].copy()
        m = m.sort_values("Observation_Date")

        m["Release_Date"] = pd.to_datetime(
            m["Release_Date"]
        ).astype("datetime64[ns]")

        columns = [series]
        m[series] = m["Value"]

        if series == "CPIAUCSL":
            m["Inflation_YoY"] = m["Value"].pct_change(12) * 100
            columns.append("Inflation_YoY")

        m = (
            m.sort_values(["Release_Date", "Observation_Date"])
            .drop_duplicates("Release_Date", keep="last")
        )

        daily = pd.merge_asof(
            daily,
            m[["Release_Date"] + columns],
            left_on="Date",
            right_on="Release_Date",
            direction="backward",
            allow_exact_matches=False
        ).drop(columns="Release_Date")

    daily["Yield_Spread"] = daily["DGS10"] - daily["DGS3MO"]

    return daily.set_index("Date")


# Technical indicators and forecasting targets
def build_features(cleaned, macro, cfg, root):

    prices = cleaned.pivot(
        index="Date", columns="Ticker", values="Adj Close"
    ).sort_index()

    macro_daily = align_macro(macro, prices.index, cfg)
    frames = []

    for ticker in cfg["tickers"]:

        d = cleaned.loc[cleaned["Ticker"] == ticker]
        d = d.set_index("Date").sort_index()

        p, v = d["Adj Close"], d["Volume"]
        logp = np.log(p)

        adjustment = p / d["Close"]
        high = d["High"] * adjustment
        low = d["Low"] * adjustment

        f = pd.DataFrame(index=d.index)

        # Returns and momentum
        for w in [1, 5, 10, 21]:
            f[f"Return_{w}d"] = logp.diff(w)

        # Trend indicators
        for w in [10, 20, 50, 200]:
            sma = p.rolling(w).mean()
            ema = p.ewm(span=w, adjust=False, min_periods=w).mean()

            f[f"SMA_{w}"] = sma
            f[f"EMA_{w}"] = ema
            f[f"Price_SMA_{w}"] = p / sma
            f[f"Price_EMA_{w}"] = p / ema

        macd = (
            p.ewm(span=12, adjust=False).mean()
            - p.ewm(span=26, adjust=False).mean()
        )

        f["MACD"] = macd
        f["MACD_Signal"] = macd.ewm(span=9, adjust=False).mean()
        f["MACD_Histogram"] = f["MACD"] - f["MACD_Signal"]

        # Relative Strength Index
        change = p.diff()
        gain = change.clip(lower=0).rolling(14).mean()
        loss = (-change.clip(upper=0)).rolling(14).mean()

        f["RSI_14"] = 100 - 100 / (1 + gain / loss)
        f.loc[(gain == 0) & (loss == 0), "RSI_14"] = 50

        # Stochastic oscillator
        lowest = low.rolling(14).min()
        highest = high.rolling(14).max()

        f["Stochastic_K"] = 100 * (p - lowest) / (highest - lowest)
        f["Stochastic_D"] = f["Stochastic_K"].rolling(3).mean()
        f["ROC_10"] = p.pct_change(10) * 100

        # Volatility indicators
        previous = p.shift(1)

        true_range = pd.concat([
            high - low,
            (high - previous).abs(),
            (low - previous).abs()
        ], axis=1).max(axis=1)

        f["ATR_14"] = true_range.rolling(14).mean()
        f["ATR_Ratio"] = f["ATR_14"] / p

        f["BB_Width"] = (
            4 * p.rolling(20).std() / p.rolling(20).mean()
        )

        for w in [10, 21, 63]:
            f[f"Volatility_{w}"] = logp.diff().rolling(w).std()

        # Volume indicators
        f["Volume_Z"] = (
            (v - v.rolling(20).mean()) / v.rolling(20).std()
        )

        f["OBV"] = (np.sign(change).fillna(0) * v).cumsum()
        f["Volume_Price_Divergence"] = np.log1p(v).diff(5) - logp.diff(5)

        # Lagged variables
        for lag in [1, 2, 5, 10]:
            f[f"Lag_Close_{lag}"] = p.shift(lag)
            f[f"Lag_Return_{lag}"] = logp.diff().shift(lag)

        # Calendar effects
        f["Day_of_Week"] = d.index.dayofweek
        f["Month"] = d.index.month
        f["Turn_of_Month"] = (
            (d.index.day <= 3) | (d.index.day >= 27)
        ).astype(int)

        # Market and sector factors
        f["Market_Return"] = np.log(prices[cfg["benchmark"]]).diff()
        f["VIX"] = prices[cfg["volatility_index"]]
        f["VIX_Change"] = f["VIX"].pct_change()
        f["Sector_Return"] = np.log(prices[SECTORS[ticker]]).diff()

        f["Rolling_Beta"] = (
            f["Return_1d"].rolling(63).cov(f["Market_Return"])
            / f["Market_Return"].rolling(63).var()
        )

        # Merge point-in-time macroeconomic factors
        f = f.join(macro_daily)

        feature_cols = f.columns.tolist()

        # Labels are separate from the input features
        f["Ticker"] = ticker
        f["Price"] = p

        for h in cfg["horizons"]:
            f[f"Target_Return_{h}d"] = logp.shift(-h) - logp
            f[f"Target_Price_{h}d"] = p.shift(-h)
            f[f"Target_Date_{h}d"] = d.index.to_series().shift(-h)

        frames.append(f.rename_axis("Date").reset_index())

    panel = pd.concat(frames, ignore_index=True)

    target_cols = [
        f"Target_Return_{h}d" for h in cfg["horizons"]
    ]

    panel = (
        panel.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=feature_cols + target_cols)
    )

    panel = panel.loc[
        (panel["Date"] >= pd.Timestamp(cfg["start_date"]))
        & (panel["Date"] < pd.Timestamp(cfg["end_date"]))
    ].sort_values(["Date", "Ticker"]).reset_index(drop=True)

    # Global chronological split
    dates = panel["Date"].drop_duplicates().sort_values().tolist()

    train_end = dates[int(len(dates) * cfg["split"]["train"]) - 1]

    val_end = dates[int(len(dates) * (
        cfg["split"]["train"] + cfg["split"]["validation"]
    )) - 1]

    panel["Split"] = np.select(
        [panel["Date"] <= train_end, panel["Date"] <= val_end],
        ["train", "validation"],
        default="test"
    )

    # Purge targets that cross partition boundaries
    last_target = panel[f"Target_Date_{max(cfg['horizons'])}d"]

    valid = (
        ((panel["Split"] == "train") & (last_target <= train_end))
        | ((panel["Split"] == "validation") & (last_target <= val_end))
        | (panel["Split"] == "test")
    )

    panel = panel.loc[valid].reset_index(drop=True)

    panel["Sequence_Eligible"] = (
        panel.groupby(["Ticker", "Split"]).cumcount()
        >= cfg["sequence_length"] - 1
    )

    panel.to_parquet(
        root / "data/processed/feature_panel.parquet",
        index=False
    )

    with open(root / "data/processed/feature_columns.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    return panel, feature_cols


# Sequence generation without crossing split boundaries
def make_sequences(panel, feature_cols, horizon=1, length=60):

    X, y, metadata = [], [], []

    for _, group in panel.groupby(["Ticker", "Split"]):

        group = group.sort_values("Date")

        if len(group) < length:
            continue

        values = group[feature_cols].to_numpy(dtype=np.float32)

        windows = np.lib.stride_tricks.sliding_window_view(
            values, length, axis=0
        ).transpose(0, 2, 1)

        X.append(windows.copy())
        y.append(group[f"Target_Return_{horizon}d"].to_numpy()[length-1:])

        metadata.append(
            group[["Ticker", "Date", "Split"]].iloc[length-1:]
        )

    return (
        np.concatenate(X),
        np.concatenate(y),
        pd.concat(metadata, ignore_index=True)
    )