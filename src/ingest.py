import os
import re
import json
import lzma

import pandas as pd
import yfinance as yf
import yaml
import requests


# 1. Configuration
def load_config(root):
    with open(root / "config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


# 2. Market data ingestion
def ingest_market(root, cfg, refresh=False):

    output = root / "data/raw/market_data.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists() and not refresh:
        return pd.read_parquet(output)

    symbols = list(dict.fromkeys(
        cfg["tickers"]
        + [cfg["benchmark"], cfg["volatility_index"]]
        + cfg["sector_etfs"]
    ))

    raw = yf.download(
        symbols,
        start=cfg["download_start"],
        end=cfg["end_date"],
        auto_adjust=False,
        group_by="ticker",
        actions=True,
        progress=False,
        threads=False
    )

    frames = []

    for ticker in symbols:

        if ticker not in raw.columns.get_level_values(0):
            raise ValueError(f"Missing ticker: {ticker}")

        df = raw[ticker].copy()

        if df["Adj Close"].notna().sum() == 0:
            raise ValueError(f"No valid prices for {ticker}")

        df["Ticker"] = ticker
        frames.append(df.rename_axis("Date").reset_index())

    market = pd.concat(frames, ignore_index=True)
    market = market.sort_values(["Ticker", "Date"])
    market.to_parquet(output, index=False)

    return market


# 3. Macroeconomic data ingestion
def ingest_macro(root, cfg):

    output = root / "data/raw/macro_data.parquet"

    if output.exists():
        return pd.read_parquet(output)

    key = os.getenv("FRED_API_KEY", "").strip()

    if not re.fullmatch(r"[a-z0-9]{32}", key):
        raise ValueError("A valid FRED API key is required.")

    frames = []

    for series in cfg["macro_series"]:

        response = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": series,
                "api_key": key,
                "file_type": "json",
                "observation_start": "2013-01-01",
                "observation_end": cfg["end_date"],
                "realtime_start": "1776-07-04",
                "realtime_end": "2023-12-31",
                "output_type": 4
            },
            timeout=60
        )

        if not response.ok:
            try:
                message = response.json().get("error_message", "")
            except ValueError:
                message = "Unable to read server response"

            message = message.replace(key, "[REDACTED]")

            raise RuntimeError(
                f"FRED request failed: {series}, "
                f"{response.status_code}, {message}"
            )

        df = pd.DataFrame(response.json()["observations"])

        df = df.rename(columns={
            "date": "Observation_Date",
            "realtime_start": "Release_Date",
            "value": "Value"
        })

        df["Value"] = pd.to_numeric(
            df["Value"], errors="coerce"
        )

        df["Series"] = series

        frames.append(df[
            ["Series", "Observation_Date", "Release_Date", "Value"]
        ].dropna())

    macro = pd.concat(frames, ignore_index=True)

    for col in ["Observation_Date", "Release_Date"]:
        macro[col] = pd.to_datetime(macro[col])

    macro.to_parquet(output, index=False)

    return macro


# Helper: Read compressed historical news
def _read_articles(root):

    files = list(
        (root / "data/raw/news_source").rglob("*.xz")
    )

    if not files:
        raise FileNotFoundError("Compressed news files not found.")

    for file in files:

        with lzma.open(file, "rt", encoding="utf-8") as f:
            articles = json.load(f)

        if isinstance(articles, dict):
            articles = (
                [articles] if "date_publish" in articles
                else articles.get("data", list(articles.values()))
            )

        for article in articles:
            if isinstance(article, dict):
                yield article


# Helper: Standardize news records
def _news_record(article, ticker, method):

    return {
        "Timestamp": article.get("date_publish"),
        "Modified": article.get("date_modify"),
        "Ticker": ticker,
        "Headline": article.get("title"),
        "Summary": article.get("description"),
        "URL": article.get("url"),
        "Match_Method": method
    }


# Helper: Clean news records
def _clean_news(news):

    news["Timestamp"] = pd.to_datetime(
        news["Timestamp"],
        utc=True,
        format="mixed",
        errors="coerce"
    )

    return (
        news.dropna(subset=["Timestamp", "Headline"])
        .drop_duplicates(
            subset=["Timestamp", "Ticker", "Headline"]
        )
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )


# 4. Historical financial news ingestion
def ingest_news(root, cfg):

    output = root / "data/raw/news_data.parquet"

    if output.exists():
        return pd.read_parquet(output)

    universe = set(cfg["tickers"])
    records = []

    for article in _read_articles(root):

        symbols = article.get("mentioned_companies") or []

        for ticker in universe.intersection(symbols):
            records.append(
                _news_record(article, ticker, "source_ticker")
            )

    if not records:
        raise ValueError("No matching financial news found.")

    news = _clean_news(pd.DataFrame(records))
    news.to_parquet(output, index=False)

    return news


# 5. Supplementary company and market news
def augment_news(root, cfg):

    news = ingest_news(root, cfg).copy()

    if "Match_Method" not in news.columns:
        news["Match_Method"] = "source_ticker"

    patterns = {
        "CAT": r"\bCaterpillar\b|\bNYSE\s*:\s*CAT\b|\$CAT\b",
        "MARKET": r"S&P\s*500|Dow Jones|Nasdaq Composite|Wall Street|stock markets?"
    }

    extra = []

    for article in _read_articles(root):

        text = " ".join(
            str(article.get(k) or "")
            for k in ["title", "description"]
        )

        for ticker, pattern in patterns.items():

            flags = re.IGNORECASE if ticker == "MARKET" else 0

            if re.search(pattern, text, flags):
                extra.append(
                    _news_record(article, ticker, "text_match")
                )

    if extra:
        news = pd.concat(
            [news, pd.DataFrame(extra)],
            ignore_index=True
        )

    news = _clean_news(news)

    news["Possible_Date_Only"] = (
        news["Timestamp"] == news["Timestamp"].dt.normalize()
    )

    output = root / "data/processed/news_augmented.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)

    news.to_parquet(output, index=False)

    return news