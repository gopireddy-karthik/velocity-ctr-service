"""Take a random sample of the Avazu click data and load it into SQLite.

Usage:  python prepare_data.py path/to/Avazu_x4.zip      (or train.csv / Kaggle's train.gz)
"""
import argparse
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DB_PATH = "data/avazu_sample.db"
COLUMNS = [
    "click", "hour", "banner_pos", "site_id", "site_category",
    "app_id", "app_category", "device_type", "device_conn_type",
]


def read_chunks(path: str):
    options = dict(usecols=COLUMNS, dtype=str, chunksize=500_000)
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as archive, archive.open("train.csv") as handle:
            yield from pd.read_csv(handle, **options)
    else:
        yield from pd.read_csv(path, **options)


def build_sample(path: str, rows: int, seed: int = 42):
    """Keep every row with the same chance, reading the big file only once."""
    rng = np.random.default_rng(seed)
    kept = None
    total = 0
    for chunk in read_chunks(path):
        total += len(chunk)
        # Give each row a random number and keep the `rows` smallest seen so far.
        chunk = chunk.assign(_key=rng.random(len(chunk)))
        kept = chunk if kept is None else pd.concat([kept, chunk])
        kept = kept.nsmallest(rows, "_key")
    return kept.drop(columns="_key"), total


def to_table(sample: pd.DataFrame) -> pd.DataFrame:
    """The raw `hour` looks like 14102100 (YYMMDDHH). Split it into a date and an hour."""
    stamp = pd.to_datetime(sample["hour"], format="%y%m%d%H")
    table = sample.drop(columns="hour")
    table["click"] = table["click"].astype(int)
    table.insert(1, "day", stamp.dt.strftime("%Y-%m-%d"))
    table.insert(2, "hour_of_day", stamp.dt.hour)
    return table.sort_values(["day", "hour_of_day"], kind="stable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--rows", type=int, default=1_000_000)
    args = parser.parse_args()

    sample, total = build_sample(args.source, args.rows)
    table = to_table(sample)
    Path(DB_PATH).parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as db:
        table.to_sql("impressions", db, if_exists="replace", index=False)
    print(f"Read {total:,} rows, saved {len(table):,} to {DB_PATH}")


if __name__ == "__main__":
    main()
