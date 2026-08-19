"""Fixed validation harness for one APS Failure experiment."""

from __future__ import annotations

import importlib
import json
import os
import tempfile
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from metric import full_report
from prepare import load_splits


ROOT = Path(__file__).resolve().parent
RESULT_PATH = ROOT / "artifacts" / "last_result.json"


def _write_json(payload: dict[str, Any]) -> None:
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=".last_result.", dir=RESULT_PATH.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temp_name, RESULT_PATH)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _validate_output(output: Any, expected_rows: int) -> tuple[np.ndarray, np.ndarray | None]:
    if not isinstance(output, dict):
        raise TypeError("model.run() must return a dict")
    missing = {"y_pred", "y_proba", "notes", "threshold"} - set(output)
    if missing:
        raise ValueError(f"model.run() omitted required keys: {sorted(missing)}")
    prediction = np.asarray(output["y_pred"]).reshape(-1)
    if len(prediction) != expected_rows or not np.isin(prediction, (0, 1)).all():
        raise ValueError("y_pred must be a binary vector with one value per validation row")
    probability = None
    if output["y_proba"] is not None:
        probability = np.asarray(output["y_proba"], dtype=float).reshape(-1)
        if len(probability) != expected_rows or not np.isfinite(probability).all():
            raise ValueError("y_proba must be finite with one value per validation row")
    if not isinstance(output["notes"], str) or not output["notes"].strip():
        raise ValueError("notes must be a non-empty string")
    threshold = np.asarray(output["threshold"], dtype=float)
    if threshold.ndim != 0 or not np.isfinite(float(threshold)):
        raise ValueError("threshold must be one finite numeric value")
    if not callable(getattr(importlib.import_module("model"), "fit_final", None)):
        raise ValueError("model.py must preserve fit_final() for the one-time final evaluation")
    return prediction.astype(np.int8), probability


def main() -> int:
    run_id = str(uuid.uuid4())
    started = time.monotonic()
    _write_json({"status": "running", "run_id": run_id})
    try:
        # model.py is agent-authored. Never expose automation credentials to it.
        os.environ.pop("CODEX_API_KEY", None)
        os.environ.pop("OPENAI_API_KEY", None)
        x_train, y_train, x_val, y_val, _, _ = load_splits()
        model = importlib.import_module("model")
        output = model.run(x_train, y_train, x_val, y_val)
        prediction, probability = _validate_output(output, len(y_val))
        result = full_report(y_val, prediction, probability)
        result.update(
            {
                "status": "ok",
                "run_id": run_id,
                "duration_seconds": round(time.monotonic() - started, 3),
                "notes": output["notes"].strip(),
                "threshold": float(output["threshold"]),
            }
        )
        _write_json(result)
        print(json.dumps(result, sort_keys=True))
        return 0
    except BaseException as error:
        failure = {
            "status": "error",
            "run_id": run_id,
            "duration_seconds": round(time.monotonic() - started, 3),
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        _write_json(failure)
        print(json.dumps(failure, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
