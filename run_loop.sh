#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"

N_ITERATIONS="${N_ITERATIONS:-12}"
CODEX_CALL_TIMEOUT="${CODEX_CALL_TIMEOUT:-300}"
EXPERIMENT_TIME_BUDGET="${EXPERIMENT_TIME_BUDGET:-60}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export EXPERIMENT_TIME_BUDGET

mkdir -p artifacts
touch artifacts/log.jsonl

if ! grep -q '"kept":true' artifacts/log.jsonl; then
  echo "No kept result found; measuring and recording the committed baseline."
  "$PYTHON_BIN" scripts/run_experiment_once.py
  baseline_status=$?
  if [ "$baseline_status" -ne 0 ]; then
    echo "Baseline failed (exit $baseline_status). See artifacts/last_result.json." >&2
    exit "$baseline_status"
  fi
  "$PYTHON_BIN" scripts/log_attempt.py \
    --hypothesis "Initial median-imputed balanced random-forest baseline" \
    --kept
  git add artifacts/log.jsonl
  git commit -m "Record initial validation baseline"
fi

for i in $(seq 1 "$N_ITERATIONS"); do
  echo "=== Iteration $i / $N_ITERATIONS ==="
  summary_path="artifacts/iter_${i}_summary.txt"
  "$PYTHON_BIN" scripts/run_with_timeout.py "$CODEX_CALL_TIMEOUT" \
    codex exec \
      --sandbox workspace-write \
      --ask-for-approval never \
      --ephemeral \
      --json \
      --output-last-message "$summary_path" \
      "Follow AGENTS.md's per-experiment protocol exactly once. This is iteration $i of $N_ITERATIONS." \
    >> artifacts/codex_stdout.jsonl 2>> artifacts/codex_stderr.log
  call_status=$?
  if [ "$call_status" -ne 0 ]; then
    echo "Iteration $i exited with status $call_status; continuing." >&2
  fi
  echo "--- iteration $i summary ---"
  if [ -f "$summary_path" ]; then
    cat "$summary_path"
  fi
done

echo "Loop complete. Best kept validation result:"
"$PYTHON_BIN" -c 'import json; from pathlib import Path; e=[json.loads(x) for x in Path("artifacts/log.jsonl").read_text().splitlines() if x.strip()]; k=[x for x in e if x.get("kept")]; print(json.dumps(min(k,key=lambda x:x["total_cost"]),indent=2))'

