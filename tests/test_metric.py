import math

import pytest

from metric import full_report, total_cost


def test_total_cost_uses_official_asymmetry():
    truth = [0, 0, 1, 1]
    prediction = [0, 1, 0, 1]
    assert total_cost(truth, prediction) == 510


def test_full_report_confusion_and_auc():
    report = full_report([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.8, 0.4, 0.9])
    assert report["fp"] == report["fn"] == report["tp"] == report["tn"] == 1
    assert report["recall"] == report["precision"] == 0.5
    assert math.isclose(report["roc_auc"], 0.75)


def test_metric_rejects_non_binary_predictions():
    with pytest.raises(ValueError, match="binary"):
        total_cost([0, 1], [0, 2])

