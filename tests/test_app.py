import pandas as pd
from fastapi.testclient import TestClient

from app import app
from prepare_data import to_table
from train import clicks_captured, split_by_day

IMPRESSION = {
    "ad_id": "ad_123", "banner_pos": "a", "site_id": "a", "site_category": "a",
    "app_id": "a", "app_category": "a", "device_type": "a",
    "device_conn_type": "a", "hour_of_day": 14,
}


def post(body):
    with TestClient(app) as client:
        return client.post("/predict_ctr", json=body)


def test_predict_returns_a_probability():
    response = post(IMPRESSION)
    assert response.status_code == 200
    assert response.json()["ad_id"] == "ad_123"
    assert 0.0 <= response.json()["click_probability"] <= 1.0


def test_predict_accepts_values_never_seen_in_training():
    assert post({**IMPRESSION, "site_id": "brand-new-site"}).status_code == 200


def test_predict_rejects_a_missing_field():
    body = {key: value for key, value in IMPRESSION.items() if key != "site_id"}
    assert post(body).status_code == 422


def test_raw_timestamp_is_split_into_day_and_hour():
    raw = pd.DataFrame({"click": ["1"], "hour": ["14102113"], "banner_pos": ["0"]})
    row = to_table(raw).iloc[0]
    assert (row["day"], row["hour_of_day"], row["click"]) == ("2014-10-21", 13, 1)


def test_test_days_come_after_training_days(toy_table):
    train, test = split_by_day(toy_table, test_days=1)
    assert train["day"].max() < test["day"].min()


def test_clicks_captured_counts_the_highest_scores():
    clicked = pd.Series([1, 0, 0, 0, 1])
    assert clicks_captured(clicked, pd.Series([0.9, 0.1, 0.2, 0.3, 0.4]).to_numpy(), 0.2) == 0.5
