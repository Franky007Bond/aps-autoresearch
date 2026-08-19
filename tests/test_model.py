import numpy as np
import pandas as pd

import model
from metric import total_cost


def test_threshold_sweep_finds_lower_cost_boundary():
    truth = np.array([1, 0, 1, 0], dtype=np.int8)
    probability = np.array([0.9, 0.8, 0.4, 0.1])
    threshold, cost = model._minimum_cost_threshold(truth, probability)
    prediction = (probability >= threshold).astype(np.int8)
    assert cost == total_cost(truth, prediction) == 10
    assert threshold == 0.4


def test_model_contract_on_small_synthetic_data():
    rng = np.random.default_rng(7)
    train = pd.DataFrame(rng.normal(size=(120, 6)))
    validation = pd.DataFrame(rng.normal(size=(40, 6)))
    train.iloc[::9, 1] = np.nan
    validation.iloc[::7, 1] = np.nan
    y_train = (train[0].fillna(0).to_numpy() > 0.8).astype(np.int8)
    y_val = (validation[0].fillna(0).to_numpy() > 0.8).astype(np.int8)
    output = model.run(train, y_train, validation, y_val)
    assert set(("y_pred", "y_proba", "notes", "threshold")) <= set(output)
    assert len(output["y_pred"]) == len(validation)
    assert np.isin(output["y_pred"], (0, 1)).all()

