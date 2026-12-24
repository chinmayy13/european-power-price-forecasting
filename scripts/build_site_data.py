"""Export the data behind the project website (docs/).

The page shows nothing that the pipeline did not produce. This script collects
those outputs into one JSON file:

  - forecasts              submission.csv
  - market price and
    load / wind / solar    the raw OPSD file, passed through the same cleaning
                           and feature code as main.py so the rows line up
  - QA statistics          qa_output/data_quality_report.txt
  - feature importance
    and AI commentary      qa_output/llm_log.txt

Run it from the repository root after `python main.py`:

    python scripts/build_site_data.py
"""

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_cleaning import clean_data  # noqa: E402
from src.feature_engineering import create_features  # noqa: E402

RAW_COLUMNS = {
    "DE_LU_price_day_ahead": "price",
    "DE_load_forecast_entsoe_transparency": "load",
    "DE_wind_generation_actual": "wind",
    "DE_solar_generation_actual": "solar",
}


def read_raw(path):
    """Same columns and names as src/data_ingestion.py, with a configurable path."""
    df = pd.read_csv(path, usecols=["utc_timestamp", *RAW_COLUMNS])
    return df.rename(columns=RAW_COLUMNS)


def iso(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_qa_report(text):
    rows = int(re.search(r"Rows:\s*(\d+)", text).group(1))
    table = text.split("Basic statistics:")[1].strip().splitlines()
    columns = table[0].split()
    stats = {}
    for line in table[1:]:
        parts = line.split()
        if len(parts) == len(columns) + 1:
            stats[parts[0]] = dict(zip(columns, map(float, parts[1:])))
    return rows, columns, stats


def parse_llm_log(text):
    entries = []
    for block in text.split("----------------"):
        if "PROMPT:" not in block or "OUTPUT:" not in block:
            continue
        prompt, output = block.split("OUTPUT:", 1)
        entries.append({
            "prompt": prompt.split("PROMPT:", 1)[1].strip(),
            "output": output.strip(),
        })
    return entries


def parse_importance(entries):
    """Feature importances as written into the prompt of the last importance call."""
    for entry in reversed(entries):
        if entry["prompt"].startswith("Explain why these features are important"):
            pairs = re.findall(r"^(\w+):\s*([0-9.]+)\s*$", entry["prompt"], flags=re.M)
            return [{"feature": name, "importance": float(value)} for name, value in pairs]
    return []


def unique_entries(entries):
    """The log is appended on every run; keep the latest entry of each prompt type."""
    latest = {}
    for entry in entries:
        key = entry["prompt"].splitlines()[0].strip()
        latest[key] = entry
    return list(latest.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default=ROOT / "data/raw/time_series_60min_singleindex.csv")
    parser.add_argument("--out", default=ROOT / "docs/assets/data.json")
    args = parser.parse_args()

    forecasts = pd.read_csv(ROOT / "submission.csv")["y_pred"].to_numpy()
    n_test = len(forecasts)

    clean = clean_data(read_raw(args.raw))
    features = create_features(clean.copy())

    # train_model.py tests on the last 20 % of the feature frame, in time order
    test = features.iloc[-n_test:].copy()
    test["model"] = forecasts
    stamps = pd.to_datetime(test["utc_timestamp"], utc=True)
    if not (stamps.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise SystemExit("Test window is not one row per hour; the page assumes it is.")

    mae_model = float((test["model"] - test["price"]).abs().mean())
    mae_baseline = float(test["price"].diff().abs().dropna().mean())   # price_t ~ price_(t-1)

    # Forecasts are rounded to keep the file small, but never so far that an hour
    # changes side: the signal is the sign of (forecast - market).
    price = test["price"].round(2)
    side = test["model"] > price
    decimals = next(d for d in range(2, 9) if ((test["model"].round(d) > price) == side).all())

    daily = (
        clean.assign(day=pd.to_datetime(clean["utc_timestamp"], utc=True).dt.floor("D"))
        .groupby("day")["price"].agg(["mean", "min", "max"])
        .asfreq("D")
    )

    qa_rows, qa_columns, qa_stats = parse_qa_report((ROOT / "qa_output/data_quality_report.txt").read_text())
    log_entries = parse_llm_log((ROOT / "qa_output/llm_log.txt").read_text())

    out = {
        "meta": {
            "generated": date.today().isoformat(),
            "rows_after_cleaning": qa_rows,
            "period": [iso(clean["utc_timestamp"].iloc[0]), iso(clean["utc_timestamp"].iloc[-1])],
            "n_test": n_test,
            "mae_model": round(mae_model, 3),
            "mae_baseline": round(mae_baseline, 3),
        },
        "test": {
            "start": iso(stamps.iloc[0]),
            "market": [round(float(v), 2) for v in test["price"]],
            "model": [round(float(v), decimals) for v in test["model"]],
            "load": [int(round(v)) for v in test["load"]],
            "wind": [int(round(v)) for v in test["wind"]],
            "solar": [int(round(v)) for v in test["solar"]],
        },
        "history": {
            "start": daily.index[0].strftime("%Y-%m-%d"),
            "mean": [None if pd.isna(v) else round(float(v), 2) for v in daily["mean"]],
            "min": [None if pd.isna(v) else round(float(v), 2) for v in daily["min"]],
            "max": [None if pd.isna(v) else round(float(v), 2) for v in daily["max"]],
        },
        "qa": {"columns": qa_columns, "stats": qa_stats},
        "importance": parse_importance(log_entries),
        "llm_log": unique_entries(log_entries),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    print(f"\nWrote {out_path} ({out_path.stat().st_size / 1024:.0f} kB)")
    print(f"Test window {out['test']['start']} + {n_test} h | MAE model {mae_model:.2f} | persistence {mae_baseline:.2f}")
    print(f"Forecast above market in {int(side.sum())} hours, below or equal in {int((~side).sum())} "
          f"(forecasts stored with {decimals} decimals)")


if __name__ == "__main__":
    main()
