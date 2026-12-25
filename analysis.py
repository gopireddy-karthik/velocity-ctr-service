"""Run every query in sql/ and print the results."""
import sqlite3
from pathlib import Path

import pandas as pd

from prepare_data import DB_PATH


def main():
    with sqlite3.connect(DB_PATH) as db:
        for path in sorted(Path("sql").glob("*.sql")):
            print(f"\n=== {path.name} ===")
            print(pd.read_sql_query(path.read_text(), db).to_string(index=False))


if __name__ == "__main__":
    main()
