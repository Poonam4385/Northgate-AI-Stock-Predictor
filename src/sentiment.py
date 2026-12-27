import os
import json
import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
from src.text_cleaning import clean_financial_text, PREPROCESS_VERSION


def score_news(root, batch_size=32, refresh=False):
    output = root / "data/processed/news_scored.parquet"

    if output.exists() and not refresh:
        cached = pd.read_parquet(output)
        if (
            "Text_Preprocess_Version" in cached
            and cached["Text_Preprocess_Version"].eq(PREPROCESS_VERSION).all()
        ):
            return cached

    news = pd.read_parquet(
        root / "data/processed/news_aligned.parquet"
    )

    news["Text"] = (
        news["Headline"].fillna("").astype(str) + ". "
        + news["Summary"].fillna("").astype(str)
    ).str.replace(r"\s+", " ", regex=True).str.strip()

    tickers = set(news["Ticker"]) - {"MARKET"}

    news["Text"] = news["Text"].map(
        lambda t: clean_financial_text(t, tickers)
    )

    texts = news["Text"].drop_duplicates().tolist()

    torch.set_num_threads(min(4, os.cpu_count() or 1))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained(
        "ProsusAI/finbert"
    ).to(device).eval()

    labels = {
        str(v).lower(): int(k)
        for k, v in model.config.id2label.items()
    }

    assert {"positive", "negative", "neutral"} <= labels.keys()

    try:
        vader = SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        vader = SentimentIntensityAnalyzer()

    probabilities = []

    print(f"Unique articles: {len(texts):,}")
    print(f"Processing device: {device}")

    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):

            batch = tokenizer(
                [t.lower() for t in texts[i:i + batch_size]],
                padding=True,
                truncation=True,
                max_length=96,
                return_tensors="pt"
            ).to(device)

            probs = model(**batch).logits.softmax(dim=1)
            probabilities.append(probs.cpu().numpy())

            if i % (batch_size * 20) == 0:
                print(f"Processed {min(i + batch_size, len(texts)):,}"
                      f" / {len(texts):,}")

    p = np.concatenate(probabilities)

    scores = pd.DataFrame({
        "Text": texts,
        "Positive": p[:, labels["positive"]],
        "Negative": p[:, labels["negative"]],
        "Neutral": p[:, labels["neutral"]],
        "FinBERT": p[:, labels["positive"]] - p[:, labels["negative"]],
        "VADER": [
            vader.polarity_scores(t)["compound"] for t in texts
        ]
    })

    scores["Confidence"] = p.max(axis=1)

    news = news.merge(
        scores, on="Text", how="left", validate="many_to_one"
    )

    assert news[["FinBERT", "VADER"]].notna().all().all()

    news["Text_Preprocess_Version"] = PREPROCESS_VERSION

    news.to_parquet(output, index=False)

    return news


def _aggregate_daily(news, dates):
    daily = news.groupby("Session_Date").agg(
        FinBERT=("FinBERT", "mean"),
        VADER=("VADER", "mean"),
        News_Count=("Text", "size")
    ).reindex(dates).fillna(0).rename_axis("Date")

    daily["News_Count"] = daily["News_Count"].astype(int)
    count = daily["News_Count"]

    daily["News_Available"] = (count > 0).astype(int)

    sentiment = daily["FinBERT"].rolling(3, min_periods=1).mean()

    daily["Sentiment_Momentum_3d"] = (
        sentiment - sentiment.shift(3)
    ).fillna(0)

    historical = count.shift(1).rolling(21, min_periods=5)

    daily["News_Spike"] = (
        (count > historical.mean() + 2 * historical.std(ddof=0))
        & (count > 0)
    ).astype(int)

    return daily


def build_sentiment_features(news, cfg, root):
    market = pd.read_parquet(
        root / "data/processed/market_cleaned.parquet"
    )

    dates = pd.DatetimeIndex(
        pd.to_datetime(
            market.loc[
                market["Ticker"] == cfg["benchmark"], "Date"
            ]
        ).drop_duplicates().sort_values(),
        name="Date"
    ).normalize()

    news = news.copy()

    news["Session_Date"] = (
        pd.to_datetime(news["Session_Date"])
        .dt.tz_localize(None)
        .dt.normalize()
    )

    # Remove repeated article–stock combinations.
    news = news.drop_duplicates(
        ["Session_Date", "Ticker", "Text"]
    )

    frames = [
        _aggregate_daily(
            news.loc[news["Ticker"] == ticker], dates
        ).assign(Ticker=ticker).reset_index()
        for ticker in cfg["tickers"]
    ]

    daily = pd.concat(frames, ignore_index=True)

    # Market-wide sentiment, without counting multi-stock articles twice.
    market_daily = _aggregate_daily(
        news.drop_duplicates(["Session_Date", "Text"]),
        dates
    ).add_prefix("Market_").reset_index()

    daily = daily.merge(
        market_daily, on="Date", validate="many_to_one"
    )

    daily["Market_Mood"] = np.select(
        [
            daily["Market_News_Count"] == 0,
            daily["Market_FinBERT"] > 0.1,
            daily["Market_FinBERT"] < -0.1
        ],
        ["No News", "Bullish", "Bearish"],
        default="Neutral"
    )

    sentiment_features = [
        c for c in daily.columns
        if c not in ["Date", "Ticker", "Market_Mood"]
    ]

    assert not daily.duplicated(["Date", "Ticker"]).any()
    assert daily[sentiment_features].notna().all().all()

    daily.to_parquet(
        root / "data/processed/sentiment_daily.parquet",
        index=False
    )

    (root / "data/processed/sentiment_columns.json").write_text(
        json.dumps(sentiment_features, indent=2)
    )

    return daily, sentiment_features