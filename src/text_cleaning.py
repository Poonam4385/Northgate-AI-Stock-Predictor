import re

PREPROCESS_VERSION = "financial_text_v2"

ABBREVIATIONS = {
    "EPS": "earnings per share",
    "EBITDA": "earnings before interest taxes depreciation and amortization",
    "YOY": "year over year",
    "QOQ": "quarter over quarter",
    "FOMC": "Federal Open Market Committee",
    "GDP": "gross domestic product",
    "CPI": "consumer price index"
}


def clean_financial_text(text, tickers):

    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.I)

    text = re.sub(
        r"\b(?:NYSE|NASDAQ|AMEX)\s*:\s*\$?[A-Z]{1,6}\b",
        " ", text
    )

    if tickers:
        symbols = "|".join(
            re.escape(t) for t in sorted(tickers, key=len, reverse=True)
        )

        text = re.sub(
            rf"(?<!\w)\$?(?:{symbols})(?!\w)",
            " ", text
        )

    for abbreviation, expanded in ABBREVIATIONS.items():

        text = re.sub(
            rf"\b{abbreviation}\b", expanded,
            text, flags=re.I
        )

    text = re.sub(
        r"\b(?:read more|click here|all rights reserved|"
        r"sign up for our newsletter)\b",
        " ", text, flags=re.I
    )

    return re.sub(r"\s+", " ", text).strip()
