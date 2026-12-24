"""Export the data behind the project website (docs/).

The page works from the pipeline's own outputs. This script collects them into
one JSON file:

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
from decimal import ROUND_HALF_UP, Decimal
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

# A day of the price history needs at least this many hourly values. The series starts
# at 22:00 UTC, so its first calendar day in UTC holds two hours and is left out.
MIN_HOURS_PER_DAY = 12


def read_raw(path):
    """Same columns and names as src/data_ingestion.py, with a configurable path."""
    df = pd.read_csv(path, usecols=["utc_timestamp", *RAW_COLUMNS])
    return df.rename(columns=RAW_COLUMNS)


def iso(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_qa_report(text):
    found = re.search(r"Rows:\s*(\d+)", text)
    if not found or "Basic statistics:" not in text:
        raise SystemExit("qa_output/data_quality_report.txt does not look like the report main.py writes "
                         "(no 'Rows:' line or no 'Basic statistics:' table).")
    rows = int(found.group(1))
    table = text.split("Basic statistics:")[1].strip().splitlines()
    columns = table[0].split()
    stats = {}
    for line in table[1:]:
        parts = line.split()
        if len(parts) == len(columns) + 1:
            stats[parts[0]] = dict(zip(columns, map(float, parts[1:])))
    return rows, columns, stats


def parse_llm_log(text):
    """Entries as log_llm() writes them: PROMPT, OUTPUT, then a line of 16 dashes."""
    entries = []
    # Split on the separator line only, so dashes inside an answer (a table, a rule) stay in it.
    for block in re.split(r"(?m)^-{16}\s*(?=PROMPT:\n|\Z)", text):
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
        # Numbers are masked: the signal prompt starts with the forecast, which changes from run to run.
        key = re.sub(r"-?\d+(?:\.\d+)?", "#", entry["prompt"].splitlines()[0].strip())
        latest[key] = entry
    return list(latest.values())


def last_logged_hour(entries):
    """Forecast and market price of the last test hour, as main.py wrote them into its prompts."""
    for entry in reversed(entries):
        found = re.search(r"^Forecast price: (-?[0-9.]+) .*\nMarket price: (-?[0-9.]+) ", entry["prompt"], flags=re.M)
        if found:
            return float(found.group(1)), float(found.group(2))
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default=ROOT / "data/raw/time_series_60min_singleindex.csv")
    parser.add_argument("--out", default=ROOT / "docs/assets/data.json")
    parser.add_argument("--skip-run-check", action="store_true",
                        help="write the file even if the log's last hour differs from submission.csv")
    args = parser.parse_args()

    inputs = {
        Path(args.raw): "the raw data: time_series_60min_singleindex.csv from Open Power System Data, placed in data/raw/",
        ROOT / "submission.csv": "the forecasts that main.py writes",
        ROOT / "qa_output/data_quality_report.txt": "the QA report that main.py writes",
        ROOT / "qa_output/llm_log.txt": "the commentary log that main.py writes",
    }
    for path, what in inputs.items():
        if not path.is_file():
            raise SystemExit(f"Missing {path} ({what}).")

    forecasts = pd.read_csv(ROOT / "submission.csv")["y_pred"].to_numpy()
    n_test = len(forecasts)
    if n_test == 0:
        raise SystemExit("submission.csv has no forecasts.")

    clean = clean_data(read_raw(args.raw))
    features = create_features(clean.copy())
    if n_test > len(features):
        raise SystemExit(f"submission.csv has {n_test} rows, but the raw file gives only {len(features)} feature rows.")

    # train_model.py tests on the last 20 % of the feature frame, in time order
    test = features.iloc[-n_test:].copy()
    test["model"] = forecasts
    stamps = pd.to_datetime(test["utc_timestamp"], utc=True)
    if not (stamps.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise SystemExit("Test window is not one row per hour; the page assumes it is.")

    qa_rows, qa_columns, qa_stats = parse_qa_report(
        (ROOT / "qa_output/data_quality_report.txt").read_text(encoding="utf-8"))
    log_entries = parse_llm_log((ROOT / "qa_output/llm_log.txt").read_text(encoding="utf-8"))

    # The inputs must come from one run. main.py logs the forecast and the market price of the
    # last test hour, so those two numbers have to be the last row here as well.
    logged = last_logged_hour(log_entries)
    if logged and not args.skip_run_check:
        got = float(test["model"].iloc[-1]), float(test["price"].iloc[-1])
        if abs(got[0] - logged[0]) > 0.006 or abs(got[1] - logged[1]) > 0.006:
            raise SystemExit(
                f"Last test hour here is {iso(stamps.iloc[-1])}: forecast {got[0]:.2f}, market {got[1]:.2f}. "
                f"The last run logged forecast {logged[0]:.2f}, market {logged[1]:.2f}. "
                "submission.csv, the raw file and qa_output/llm_log.txt do not seem to come from the same run. "
                "Run main.py again, or pass --skip-run-check if the log is from another run on purpose.")
    split_size = len(features) - int(len(features) * 0.8)
    if split_size != n_test:
        print(f"Note: the 80/20 split of this raw file has {split_size} test hours, submission.csv has {n_test}. "
              "The forecasts are matched to the last hours of the file.", file=sys.stderr)

    mae_model = float((test["model"] - test["price"]).abs().mean())
    mae_baseline = float(test["price"].diff().abs().dropna().mean())   # price_t ~ price_(t-1)

    # Forecasts go into the file as they stand in submission.csv. Rounding them here and again
    # on the page would move some of them by 0.01 against a direct rounding of the csv value.
    side = test["model"] > test["price"].round(2)

    daily = (
        clean.assign(day=pd.to_datetime(clean["utc_timestamp"], utc=True).dt.floor("D"),
                     cents=(clean["price"] * 100).round().astype("int64"))
        .groupby("day").agg(cents=("cents", "sum"), min=("price", "min"), max=("price", "max"), count=("price", "count"))
    )
    daily = daily[daily["count"] >= MIN_HOURS_PER_DAY].asfreq("D")
    if daily["count"].isna().any():
        raise SystemExit(f"A day inside the price history has fewer than {MIN_HOURS_PER_DAY} hourly prices. "
                         "The history chart expects one value for every day.")
    # Prices are whole cents. The daily mean is taken from their sum and rounded half up, so a mean
    # that ends on half a cent does not depend on how a library version adds floats.
    daily["mean"] = [float((Decimal(int(c)) / (100 * int(n))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
                     for c, n in zip(daily["cents"], daily["count"])]

    out = {
        "meta": {
            "rows_after_cleaning": qa_rows,
            "period": [iso(clean["utc_timestamp"].iloc[0]), iso(clean["utc_timestamp"].iloc[-1])],
            "n_test": n_test,
            "mae_model": round(mae_model, 3),
            "mae_baseline": round(mae_baseline, 3),
        },
        "test": {
            "start": iso(stamps.iloc[0]),
            "market": [round(float(v), 2) for v in test["price"]],
            "model": [float(v) for v in test["model"]],
            "load": [int(round(v)) for v in test["load"]],
            "wind": [int(round(v)) for v in test["wind"]],
            "solar": [int(round(v)) for v in test["solar"]],
        },
        "history": {
            "start": daily.index[0].strftime("%Y-%m-%d"),
            "mean": [round(float(v), 2) for v in daily["mean"]],
            "min": [round(float(v), 2) for v in daily["min"]],
            "max": [round(float(v), 2) for v in daily["max"]],
        },
        "qa": {"columns": qa_columns, "stats": qa_stats},
        "importance": parse_importance(log_entries),
        "llm_log": unique_entries(log_entries),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path} ({out_path.stat().st_size / 1024:.0f} kB)")
    print(f"Test window {out['test']['start']} + {n_test} h | MAE model {mae_model:.2f} | persistence {mae_baseline:.2f}")
    print(f"Forecast above market in {int(side.sum())} hours, below or equal in {int((~side).sum())}")


if __name__ == "__main__":
    main()
