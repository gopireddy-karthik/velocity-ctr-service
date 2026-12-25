"""Time 200 one-after-another requests against a locally running server.

Start the server first:  uvicorn app:app --port 8000
This measures single-user latency, not behaviour under concurrent load.
"""
import sqlite3
import time

import numpy as np
import pandas as pd
import requests

from prepare_data import DB_PATH
from train import FEATURES

ENDPOINT = "http://127.0.0.1:8000/predict_ctr"
TOTAL_REQUESTS = 200


def main():
    with sqlite3.connect(DB_PATH) as db:
        rows = pd.read_sql_query(f"SELECT * FROM impressions LIMIT {TOTAL_REQUESTS}", db)

    latencies = []
    for number, body in enumerate(rows[FEATURES].to_dict("records")):
        start = time.perf_counter()
        response = requests.post(ENDPOINT, json={"ad_id": f"ad_{number}", **body}, timeout=5)
        latencies.append((time.perf_counter() - start) * 1000)
        response.raise_for_status()

    print(f"{len(latencies)} sequential requests")
    for label, value in [("p50", 50), ("p99", 99)]:
        print(f"{label}: {np.percentile(latencies, value):.2f} ms")


if __name__ == "__main__":
    main()
