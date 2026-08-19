"""Run the single, label-blind evaluation on the official 16k test set."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metric import full_report
from prepare import load_splits


ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "artifacts" / "log.jsonl"
RESULT_PATH = ROOT / "artifacts" / "final_result.json"


def _best_kept_entry() -> dict[str, Any]:
    if not LOG_PATH.exists():
        raise RuntimeError("artifacts/log.jsonl does not exist; run the baseline and loop first")
    entries: list[dict[str, Any]] = []
    for line_number, line in enumerate(LOG_PATH.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"invalid JSON on log line {line_number}") from error
        if entry.get("kept") and entry.get("total_cost") is not None:
            entries.append(entry)
    if not entries:
        raise RuntimeError("no kept validation result is recorded")
    return min(entries, key=lambda entry: int(entry["total_cost"]))


def _write_json(payload: dict[str, Any]) -> None:
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=".final_result.", dir=RESULT_PATH.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temp_name, RESULT_PATH)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Retrain the best committed model on train+val and evaluate test exactly once."
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Required acknowledgement that this consumes the one-time official test evaluation.",
    )
    args = parser.parse_args()
    if not args.confirm:
        parser.error("pass --confirm only when the research loop is finished")

    best = _best_kept_entry()
    threshold = best.get("threshold")
    if threshold is None:
        raise RuntimeError("the best kept log entry has no threshold for label-blind final prediction")

    x_train, y_train, x_val, y_val, x_test, y_test = load_splits()
    x_full = pd.concat([x_train, x_val], ignore_index=True)
    y_full = np.concatenate([y_train, y_val])
    # model.py is agent-authored. Never expose automation credentials to it.
    os.environ.pop("CODEX_API_KEY", None)
    os.environ.pop("OPENAI_API_KEY", None)
    model = importlib.import_module("model")
    final_output = model.fit_final(x_full, y_full, x_test, float(threshold))
    if not isinstance(final_output, dict) or "y_pred" not in final_output:
        raise TypeError("model.fit_final() must return a dict containing y_pred")
    report = full_report(y_test, final_output["y_pred"], final_output.get("y_proba"))
    report.update(
        {
            "status": "ok",
            "validation_total_cost": int(best["total_cost"]),
            "threshold": float(threshold),
            "source_hypothesis": best.get("hypothesis"),
        }
    )
    _write_json(report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
