"""Shared pytest setup.

The real data can't be committed, so tests train on a small made-up table.
Keeping this file in the project root also lets plain `pytest` import app.py and train.py.
"""
import numpy as np
import pandas as pd
import pytest

from app import app
from train import FEATURES, build_model


@pytest.fixture(scope="session")
def toy_table():
    rng = np.random.default_rng(0)
    rows = 600
    table = pd.DataFrame({name: rng.choice(["a", "b", "c"], rows) for name in FEATURES})
    table["hour_of_day"] = rng.integers(0, 24, rows)
    table["day"] = np.repeat(["2014-10-21", "2014-10-22", "2014-10-23"], rows // 3)
    table["click"] = rng.binomial(1, 0.2, rows)
    return table


@pytest.fixture(scope="session", autouse=True)
def trained_model(toy_table):
    app.state.model = build_model(min_frequency=2).fit(toy_table[FEATURES], toy_table["click"])
    yield
    app.state.model = None
