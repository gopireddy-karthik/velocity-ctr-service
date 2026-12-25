# velocity-ctr-service

Which mobile ad impressions get clicked? This project answers that in SQL, trains a click
prediction model on real data, and serves the model through a small FastAPI endpoint.

## Data

[Avazu click-through data](https://www.kaggle.com/c/avazu-ctr-prediction/data), 21 to 30 October 2014,
downloaded from the [reczoo/Avazu_x4](https://huggingface.co/datasets/reczoo/Avazu_x4) mirror.
I use a random sample of 1,000,000 rows from its 32.3 million row training file.
The data is not included in this repo.

## Findings (SQL, in `sql/`)

| Question | Answer |
|---|---|
| Overall click-through rate (CTR) | 16.95% |
| Websites vs apps | Websites 19.79%, apps 11.93%. Websites were ahead on all 10 days |
| Banner position 1 vs 0, all traffic | Position 1 looks better: 18.21% vs 16.45% |
| Same comparison inside each channel | Position 0 is better: apps 12.12% vs 9.04%, websites 20.12% vs 19.30% |

The last two rows disagree because of the traffic mix (Simpson's paradox). Position 1 is mostly
website traffic, which clicks more anyway.

**Recommendation:** report and compare CTR separately for apps and websites. Do not move ads to
position 1 based on the overall number; test it first with an A/B experiment.

## Model

Logistic regression on 8 fields, trained on 21 to 28 October and tested on 29 and 30 October.

| Scoring method | AUC | Log loss | Clicks found in top 20% of impressions |
|---|---|---|---|
| Same score for every ad | 0.500 | 0.444 | 20.0% |
| Banner position only | 0.525 | 0.443 | 22.2% |
| Logistic regression | 0.725 | 0.398 | 41.1% |

AUC is the chance that a clicked impression is scored above an unclicked one. Accuracy is not used,
because always predicting "no click" would already be about 83% accurate.

So the 20% of impressions the model ranks highest hold about 41% of all clicks, twice what a
random pick would find.

## Limits

- The data is from 2014 and only 10 days long.
- A 17% CTR is far higher than typical ad campaigns, so the public sample is likely not raw traffic.
- IDs and categories are anonymised, so a category cannot be named.
- These are observed differences, not proof of cause.

## Run it

Python 3.11 or newer. Download `Avazu_x4.zip` (1.3 GB) from the mirror above.

```bash
pip install -r requirements.txt
python prepare_data.py path/to/Avazu_x4.zip   # builds data/avazu_sample.db (a few minutes)
python analysis.py                            # runs every query in sql/
python train.py                               # prints the model table, saves ctr_model.pkl
uvicorn app:app --port 8000
```

Then open http://127.0.0.1:8000/docs to try the endpoint. Example request body:

```json
{"ad_id": "ad_1", "banner_pos": "0", "site_id": "1fbe01fe", "site_category": "28905ebd",
 "app_id": "ecad2386", "app_category": "07d7df22", "device_type": "1",
 "device_conn_type": "0", "hour_of_day": 14}
```

With the server running, `python benchmark.py` times 200 requests sent one after another.
On a 4-core cloud machine: p50 17 ms, p99 24 ms. This is not a concurrent load test.

Tests need no data: `pip install -r requirements-dev.txt`, then `pytest`.
