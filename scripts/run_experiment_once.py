"""Launch exactly one experiment with the configured hard time budget."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    budget = os.environ.get("EXPERIMENT_TIME_BUDGET", "60")
    child_environment = os.environ.copy()
    child_environment.pop("CODEX_API_KEY", None)
    child_environment.pop("OPENAI_API_KEY", None)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_with_timeout.py"),
        budget,
        sys.executable,
        str(ROOT / "run_experiment.py"),
    ]
    return int(subprocess.call(command, cwd=ROOT, env=child_environment))


if __name__ == "__main__":
    raise SystemExit(main())
