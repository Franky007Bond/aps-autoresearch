"""Append one validated research attempt to artifacts/log.jsonl."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT = ROOT / "artifacts" / "last_result.json"
LOG_PATH = ROOT / "artifacts" / "log.jsonl"


def _load_result(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"status": "missing", "error": "last_result.json was not produced"}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        return {"status": "invalid", "error": f"invalid result JSON: {error}"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hypothesis", required=True)
    decision = parser.add_mutually_exclusive_group(required=True)
    decision.add_argument("--kept", action="store_true")
    decision.add_argument("--discarded", action="store_true")
    parser.add_argument("--notes", default="")
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    args = parser.parse_args()

    result = _load_result(args.result)
    status = result.get("status", "unknown")
    if args.kept and status != "ok":
        parser.error("only a successful result may be kept")
    notes = args.notes.strip() or str(result.get("notes") or result.get("error") or status)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hypothesis": args.hypothesis.strip(),
        "total_cost": int(result["total_cost"]) if status == "ok" else None,
        "kept": bool(args.kept),
        "status": status,
        "notes": notes,
        "threshold": result.get("threshold") if status == "ok" else None,
        "fp": result.get("fp") if status == "ok" else None,
        "fn": result.get("fn") if status == "ok" else None,
        "duration_seconds": result.get("duration_seconds"),
    }
    if not entry["hypothesis"]:
        parser.error("hypothesis must not be blank")

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(entry, separators=(",", ":"), sort_keys=True, allow_nan=False)
    with LOG_PATH.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

