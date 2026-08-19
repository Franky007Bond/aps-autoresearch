import numpy as np
import pytest

from run_experiment import _validate_output


def test_validate_output_accepts_contract():
    prediction, probability = _validate_output(
        {
            "y_pred": np.array([0, 1]),
            "y_proba": np.array([0.2, 0.8]),
            "notes": "test",
            "threshold": 0.5,
        },
        2,
    )
    assert prediction.tolist() == [0, 1]
    assert probability.tolist() == [0.2, 0.8]


def test_validate_output_rejects_wrong_length():
    with pytest.raises(ValueError, match="one value"):
        _validate_output(
            {"y_pred": [0], "y_proba": [0.1], "notes": "test", "threshold": 0.5},
            2,
        )
