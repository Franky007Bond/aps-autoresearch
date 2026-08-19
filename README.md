# APS Failure AutoResearch

A local, CPU-oriented implementation of the autoresearch edit → evaluate → keep/discard loop for the UCI APS Failure at Scania Trucks dataset. Codex edits only `model.py`; deterministic data preparation, scoring, validation, logging, and final evaluation stay fixed.

The optimization target is the official asymmetric cost:

```text
Total_cost = 10 × false_positives + 500 × false_negatives
```

## Prerequisites

- Python 3.10 or newer
- Git
- Bash for `run_loop.sh` (Git Bash, WSL, Linux, or macOS)
- Codex CLI authenticated for non-interactive use

Codex's current non-interactive interface is `codex exec`. The loop uses an explicit workspace-write sandbox, a non-interactive approval policy, ephemeral sessions, JSONL event output, and a separate final-message file. See the [official OpenAI non-interactive-mode documentation](https://learn.chatgpt.com/docs/non-interactive-mode).

## Set up

```bash
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python prepare.py
python scripts/run_experiment_once.py
```

`prepare.py` downloads the public UCI archive, detects and skips its metadata preamble, validates the 170 numeric features, creates a fixed stratified 80/20 development split, and caches all three splits as Parquet under `artifacts/data/`.

For headless automation, expose `CODEX_API_KEY` only to the loop process. Do not commit it or place it in repository-controlled scripts. The timed harness removes `CODEX_API_KEY` and `OPENAI_API_KEY` before any agent-authored model code runs. Saved Codex CLI authentication can also be reused locally.

On POSIX, make the evaluation boundary read-only after setup:

```bash
chmod 444 prepare.py metric.py run_experiment.py final_evaluation.py scripts/*.py
```

On Windows PowerShell, the equivalent repository convention is:

```powershell
attrib +R prepare.py metric.py run_experiment.py final_evaluation.py scripts\*.py
```

## Run research

```bash
N_ITERATIONS=12 bash run_loop.sh
```

The first invocation automatically measures the committed baseline if `artifacts/log.jsonl` has no kept entry. Every later Codex invocation is fresh and reconstructs context from `AGENTS.md`, Git history, and the JSONL log. Useful controls are:

```bash
N_ITERATIONS=100 EXPERIMENT_TIME_BUDGET=60 CODEX_CALL_TIMEOUT=300 bash run_loop.sh
```

- `EXPERIMENT_TIME_BUDGET` limits model fit plus validation prediction.
- `CODEX_CALL_TIMEOUT` limits the complete Codex turn.
- `PYTHON_BIN` selects the Python executable if `python` is not on `PATH`.

The portable timeout helper terminates the subprocess tree on Windows and POSIX and returns exit status 124 on a timeout. Raw Codex JSONL, stderr, per-iteration summaries, and the latest result are generated under `artifacts/` and ignored by Git. The concise experiment history in `artifacts/log.jsonl` is committed.

## Manual smoke tests

```bash
python -m pytest -q
python scripts/run_experiment_once.py
cat artifacts/last_result.json
```

The full dataset smoke test downloads about 20 MB once and can take up to the configured experiment budget. Unit tests use synthetic data and do not require network access.

## One-time official test evaluation

Finish the loop and confirm the latest committed `model.py` corresponds to the lowest kept validation cost. Then run exactly once:

```bash
python final_evaluation.py --confirm
```

The command reads the threshold recorded for the best validation attempt, retrains through `model.fit_final()` on the combined 60,000 development rows, predicts without passing test labels into model code, and writes `artifacts/final_result.json`. Do not iterate after viewing this result.

For context, the 2016 challenge's leading reported official-test costs were 9,920, 10,900, and 11,480. A short demo should aim first to beat the baseline reliably rather than assume it will match a competition ensemble.

## Repository map

```text
AGENTS.md                   Codex's one-experiment research protocol
prepare.py                  fixed UCI download, validation, split, and cache
metric.py                   fixed official scoring implementation
run_experiment.py           fixed validation harness
model.py                    the only agent-edited file
final_evaluation.py         guarded, one-time official test evaluation
scripts/run_with_timeout.py cross-platform hard timeout
scripts/run_experiment_once.py timed experiment entry point
scripts/log_attempt.py      validated durable JSONL logging
run_loop.sh                 stateless outer Codex loop
artifacts/log.jsonl         committed experiment ledger
```
