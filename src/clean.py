import numpy as np
import pandas as pd
import pandas_market_calendars as mcal


def trading_calendar(cfg):

    end = pd.Timestamp(cfg["end_date"]) - pd.Timedelta(days=1)

    return mcal.get_calendar("NYSE").schedule(
        start_date=cfg["download_start"],
        end_date=end
    )


def clean_market(market, cfg, root):

    data = market.copy().drop_duplicates()
    data["Date"] = pd.to_datetime(data["Date"]).dt.normalize()

    if data.duplicated(["Ticker", "Date"]).any():
        raise ValueError("Conflicting ticker-date duplicates found.")

    sessions = trading_calendar(cfg).index
    price_cols = ["Open", "High", "Low", "Close", "Adj Close"]

    frames, audit = [], []

    for ticker, group in data.groupby("Ticker"):

        source = group.set_index("Date").sort_index()
        df = source.reindex(sessions)

        missing = df[price_cols].isna().any(axis=1)

        df[price_cols] = df[price_cols].ffill(limit=1)
        df["Price_Imputed"] = missing & df[price_cols].notna().all(axis=1)

        df["Volume_Missing"] = df["Volume"].isna()
        df["Volume"] = df["Volume"].fillna(0)

        invalid = (
            (df["Low"] > df[["Open", "Close", "High"]].min(axis=1) + 1e-6)
            | (df["High"] < df[["Open", "Close", "Low"]].max(axis=1) - 1e-6)
            | (df[price_cols] <= 0).any(axis=1)
        )

        returns = np.log(df["Adj Close"]).diff()
        rolling = returns.shift(1).rolling(63, min_periods=30)

        z = (returns - rolling.mean()) / rolling.std()
        q1, q3 = rolling.quantile(.25), rolling.quantile(.75)
        iqr = q3 - q1

        df["Outlier_Z"] = z.abs() > 5
        df["Outlier_IQR"] = (
            (returns < q1 - 1.5 * iqr)
            | (returns > q3 + 1.5 * iqr)
        )

        df["Ticker"] = ticker

        audit.append({
            "Ticker": ticker,
            "Rows_In": len(source),
            "Rows_Out": len(df),
            "Missing_Before": int(missing.sum()),
            "Gaps_Filled": int(df["Price_Imputed"].sum()),
            "Missing_After": int(df[price_cols].isna().any(axis=1).sum()),
            "Invalid_OHLC": int(invalid.sum()),
            "Outliers_Z": int(df["Outlier_Z"].sum()),
            "Outliers_IQR": int(df["Outlier_IQR"].sum())
        })

        frames.append(df.rename_axis("Date").reset_index())

    cleaned = pd.concat(frames, ignore_index=True)
    report = pd.DataFrame(audit)

    report.to_csv(root / "reports/data_quality_report.csv", index=False)

    assert report["Missing_After"].sum() == 0, "Unresolved price gaps"
    assert report["Invalid_OHLC"].sum() == 0, "Invalid OHLC records"

    cleaned.to_parquet(
        root / "data/processed/market_cleaned.parquet",
        index=False
    )

    return cleaned, report


def align_news(news, cfg, root):

    df = news.copy()
    schedule = trading_calendar(cfg)

    sessions = schedule.index.to_numpy(dtype="datetime64[ns]")
    closes = pd.DatetimeIndex(schedule["market_close"]).as_unit("ns").asi8

    published = pd.to_datetime(
        df["Timestamp"], utc=True, format="mixed", errors="coerce"
    )

    modified = pd.to_datetime(
        df["Modified"], utc=True, format="mixed", errors="coerce"
    ).fillna(published)

    def assign_session(timestamps):

        idx = pd.DatetimeIndex(timestamps).as_unit("ns")

        timed_positions = np.searchsorted(
            closes, idx.asi8, side="right"
        )

        dates = idx.tz_localize(None).normalize().to_numpy(
            dtype="datetime64[ns]"
        )

        date_positions = np.searchsorted(
            sessions, dates, side="right"
        )

        return np.where(
            idx == idx.normalize(),
            date_positions,
            timed_positions
        )

    positions = np.maximum(
        assign_session(published),
        assign_session(modified)
    )

    valid = published.notna().to_numpy() & (positions < len(sessions))

    df = df.loc[valid].copy()
    df["Session_Date"] = sessions[positions[valid]]

    df.to_parquet(
        root / "data/processed/news_aligned.parquet",
        index=False
    )

    return df