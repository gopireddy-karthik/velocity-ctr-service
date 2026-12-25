"""Train a click model on the earlier days and judge it on the last two.

Usage:  python prepare_data.py <data file>   then   python train.py
"""
import argparse
import sqlite3

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from prepare_data import DB_PATH

FEATURES = [
    "banner_pos", "site_id", "site_category", "app_id", "app_category",
    "device_type", "device_conn_type", "hour_of_day",
]
TEST_DAYS = 2


def split_by_day(table: pd.DataFrame, test_days: int = TEST_DAYS):
    """Train on the past and test on the future, as the model would be used."""
    first_test_day = sorted(table["day"].unique())[-test_days]
    return table[table["day"] < first_test_day], table[table["day"] >= first_test_day]


def build_model(min_frequency: int = 50) -> Pipeline:
    # Values seen fewer than `min_frequency` times share one "rare" column.
    encoder = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency)
    return Pipeline([
        ("encode", ColumnTransformer([("categories", encoder, FEATURES)])),
        ("classify", LogisticRegression(max_iter=1000)),
    ])


def baseline_scores(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """The rule to beat: each banner position's past click rate."""
    rates = train.groupby("banner_pos")["click"].mean()
    return test["banner_pos"].map(rates).fillna(train["click"].mean()).to_numpy()


def clicks_captured(clicked: pd.Series, scores: np.ndarray, top_share: float = 0.2) -> float:
    """Share of all clicks found in the `top_share` highest-scored impressions."""
    order = np.argsort(-scores, kind="stable")[: int(len(scores) * top_share)]
    return float(clicked.to_numpy()[order].sum() / clicked.sum())


def evaluate(clicked: pd.Series, scores: np.ndarray) -> dict:
    return {
        "AUC": roc_auc_score(clicked, scores),
        "log loss": log_loss(clicked, scores),
        "clicks in top 20%": clicks_captured(clicked, scores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="ctr_model.pkl")
    args = parser.parse_args()

    with sqlite3.connect(DB_PATH) as db:
        table = pd.read_sql_query("SELECT * FROM impressions", db)
    train, test = split_by_day(table)
    model = build_model().fit(train[FEATURES], train["click"])

    results = {
        "same score for every ad": evaluate(test["click"], np.full(len(test), train["click"].mean())),
        "banner position only": evaluate(test["click"], baseline_scores(train, test)),
        "logistic regression": evaluate(test["click"], model.predict_proba(test[FEATURES])[:, 1]),
    }
    # With one score for every ad there is no "top 20%": a random pick finds 20%.
    results["same score for every ad"]["clicks in top 20%"] = 0.2

    print(f"Train rows: {len(train):,}  Test rows: {len(test):,} (last {TEST_DAYS} days)")
    print(pd.DataFrame(results).T.round(4).to_string())

    joblib.dump(model, args.out)
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
