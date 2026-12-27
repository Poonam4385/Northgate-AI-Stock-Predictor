import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from src.ingest import (
    load_config,
    ingest_market,
    ingest_news,
    augment_news
)

from src.clean import clean_market, align_news
from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]


def prepare_directories():

    for folder in [
        "data/raw", "data/processed",
        "models", "reports/figures",
        "reports/weekly_reports"
    ]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)


def prepare_news():

    directory = ROOT / "data/raw/news_source"

    revision = (
        ROOT / "resources/news_source_commit.txt"
    ).read_text().strip()

    if not directory.exists():

        subprocess.run([
            "git", "clone", "--depth", "1",
            "https://github.com/FelixDrinkall/financial-news-dataset.git",
            str(directory)
        ], check=True)

        current = subprocess.check_output([
            "git", "-C", str(directory), "rev-parse", "HEAD"
        ], text=True).strip()

        if current != revision:

            subprocess.run([
                "git", "-C", str(directory), "fetch",
                "--depth", "1", "origin", revision
            ], check=True)

            subprocess.run([
                "git", "-C", str(directory),
                "checkout", "--detach", "FETCH_HEAD"
            ], check=True)

    current = subprocess.check_output([
        "git", "-C", str(directory), "rev-parse", "HEAD"
    ], text=True).strip()

    if current != revision:
        raise RuntimeError("News dataset revision does not match.")


def rebuild_data():

    prepare_directories()
    prepare_news()

    cfg = load_config(ROOT)

    source = ROOT / "resources/macro_initial_release.csv"

    shutil.copyfile(
        source, ROOT / "data/raw/macro_initial_release.csv"
    )

    macro = pd.read_csv(
        source,
        parse_dates=["Observation_Date", "Release_Date"]
    )

    assert set(macro["Series"]) == set(cfg["macro_series"])
    assert macro["Value"].notna().all()
    assert (macro["Release_Date"] >= macro["Observation_Date"]).all()

    macro.to_parquet(
        ROOT / "data/raw/macro_data.parquet", index=False
    )

    print("Macroeconomic dataset: READY")

    market = ingest_market(ROOT, cfg)

    ingest_news(ROOT, cfg)

    news = augment_news(ROOT, cfg)

    if not isinstance(news, pd.DataFrame):
        news = pd.read_parquet(
            ROOT / "data/raw/news_augmented.parquet"
        )

    clean_market(market, cfg, ROOT)
    align_news(news, cfg, ROOT)

    cleaned = pd.read_parquet(
        ROOT / "data/processed/market_cleaned.parquet"
    )

    panel, features = build_features(cleaned, macro, cfg, ROOT)

    print(f"Market records: {len(cleaned):,}")
    print(f"Macro records: {len(macro):,}")
    print(f"Modelling records: {len(panel):,}")
    print(f"Engineered features: {len(features)}")
    print("DATA REBUILD: COMPLETED")


def retrain():

    import nbformat

    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    notebooks = [
        "Week_02_Financial_Math_ML.ipynb",
        "Week_03_Deep_Learning_Sentiment.ipynb",
        "Week_04_Portfolio_Optimization_Deployment.ipynb"
    ]

    with tempfile.TemporaryDirectory() as tmp:

        kernel = Path(tmp) / "northgate"
        kernel.mkdir()

        (kernel / "kernel.json").write_text(
            json.dumps({
                "argv": [
                    sys.executable, "-m", "ipykernel_launcher",
                    "-f", "{connection_file}"
                ],
                "display_name": "Northgate Project",
                "language": "python"
            }),
            encoding="utf-8"
        )

        for filename in notebooks:

            print(f"\nExecuting {filename}", flush=True)

            notebook = nbformat.read(
                ROOT / "notebooks" / filename, as_version=4
            )

            manager = KernelManager(
                kernel_name="northgate",
                kernel_spec_manager=KernelSpecManager(
                    kernel_dirs=[tmp]
                )
            )

            client = NotebookClient(
                notebook,
                km=manager,
                timeout=7200,
                resources={"metadata": {"path": str(ROOT)}}
            )

            client.execute()

            print(f"{filename}: COMPLETED", flush=True)

    print("MODEL RETRAINING AND EVALUATION: COMPLETED")


def main():

    parser = argparse.ArgumentParser(
        description="Northgate AI Stock Predictor Pipeline"
    )

    parser.add_argument(
        "action", choices=["data", "train", "all"]
    )

    args = parser.parse_args()

    if args.action in ["data", "all"]:
        rebuild_data()

    if args.action in ["train", "all"]:
        retrain()


if __name__ == "__main__":
    main()