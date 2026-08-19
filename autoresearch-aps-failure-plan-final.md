# AutoResearch for APS Failure Prediction (Scania Trucks) — Codex CLI, Local Implementation Plan

**Handoff document for a coding agent.** This translates Karpathy's [autoresearch](https://github.com/karpathy/autoresearch) pattern — a fixed evaluation harness, one agent-editable file, a fixed time budget per experiment, and an autonomous edit→run→keep/discard loop — onto a tabular binary classification problem, driven by the **OpenAI Codex CLI**, running entirely on a local machine.

## 0. Why Codex CLI fits this pattern well

Karpathy's own README says: *"spin up your Claude/Codex or whatever you want in this repo (and disable all permissions)... prompt something like 'Hi have a look at program.md and let's kick off a new experiment!'"* — Codex is named explicitly. Codex CLI ships a **headless, non-interactive mode** (`codex exec`) purpose-built for exactly this: it runs a single agent session to completion with no human in the loop, has its own file-edit and shell tools, streams JSON events, and exits with a meaningful exit code. That means Codex can edit `model.py`, run the training script, read the result, and commit-or-revert itself — no need to hand-parse a code block out of a text response the way a raw chat-completions API loop would. The only piece built by hand is a thin outer loop that calls `codex exec` once per experiment.

## 1. Concept mapping: nanochat → APS failure

| autoresearch (nanochat) | This project (APS failure, Codex CLI) |
|---|---|
| `prepare.py` — fixed data prep, not touched by agent | `prepare.py` — fixed download/clean/split, not touched by agent |
| `train.py` — the one file the agent edits | `model.py` — the one file Codex edits (preprocessing, imbalance handling, algorithm, hyperparameters, decision threshold) |
| `program.md` — instructions/skill for the agent | `AGENTS.md` — Codex CLI's standard convention file; auto-loaded into context whenever Codex runs in this directory |
| Human spins up Claude/Codex CLI interactively | `codex exec` invoked headlessly, once per experiment, from a bash loop |
| Agent "keeps or discards" each experiment | Implemented with **git**: `git commit` on improvement, `git checkout -- model.py` to discard — Codex drives this itself via its own shell tool, per instructions in `AGENTS.md` |
| Fixed **5-minute** wall-clock budget per run | Fixed wall-clock budget per run, OS-enforced with `timeout` (§9) |
| Metric: **val_bpb**, lower is better | Metric: **Total_cost** on a held-out validation split, lower is better |
| Single NVIDIA GPU required | CPU-only — no GPU needed for tabular models on this data |
| ~12 experiments/hour, ~100 overnight | Demo = ~10–15 experiments; scale to 100+ by raising one loop-count variable (§11) |

## 2. Problem specifics the agent must respect

**Source:** [UCI APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) (same data as the Kaggle mirror). Direct, no-auth download:
`https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip`
→ unzips to `aps_failure_training_set.csv` (60,000 rows) and `aps_failure_test_set.csv` (16,000 rows). (Kaggle requires `kaggle.json` auth; UCI doesn't — prefer UCI as the primary source, Kaggle as a documented fallback.)

- **170 anonymized numeric features** (`aa_000` … ) + 1 target column `class` (`pos`/`neg`). 7 features are histograms with ~10 bins each.
- Missing values are the literal string `"na"`.
- **Severe class imbalance**: training set is 59,000 `neg` / 1,000 `pos`.
- **Official cost metric** — this is what the loop optimizes, not accuracy/F1:
  - False positive → **Cost_1 = 10** (unnecessary mechanic check)
  - False negative → **Cost_2 = 500** (missed failure → breakdown)
  - `Total_cost = 10 × FP + 500 × FN`
  - This 50:1 asymmetry makes **decision-threshold tuning** a first-class, cheap-to-try lever — make sure `AGENTS.md` says so explicitly (§7), or Codex will default to only swapping algorithms.
- **Benchmark targets** (IDA 2016 challenge, official 16k test set): 1st place **$9,920** (542 FP, 9 FN), 2nd **$10,900**, 3rd **$11,480**. Later published work spans roughly $9.9k–$14k depending on method. Treat "comfortably beats a naive baseline" as success for a demo run, not "beats $9,920."

## 3. File structure

```
aps-autoresearch/                  # git repo — Codex commits/reverts inside here
├── .git/
├── AGENTS.md                       # Codex's auto-loaded instructions (like program.md)
├── prepare.py                      # FIXED — download, clean, split. chmod 444.
├── metric.py                       # FIXED — official cost function. chmod 444.
├── run_experiment.py               # FIXED harness. chmod 444.
├── model.py                        # AGENT-EDITED — the one file Codex iterates on.
├── run_loop.sh                     # Outer driver: calls `codex exec` once per experiment.
├── pyproject.toml / requirements.txt
├── README.md                       # setup + how to run, for a human picking this up
├── .gitignore                      # excludes artifacts/data/ (large CSVs)
└── artifacts/
    ├── log.jsonl                   # one line per experiment: hypothesis, cost, kept/discarded
    ├── last_result.json            # written fresh each run by run_experiment.py
    └── data/                       # downloaded + split CSVs (gitignored)
```

`prepare.py`, `metric.py`, `run_experiment.py` are a **fixed contract**. In addition to saying so in `AGENTS.md`, make them read-only at the OS level (`chmod 444 prepare.py metric.py run_experiment.py`) — defense in depth, since `--sandbox workspace-write` alone would still technically permit Codex to overwrite them if it misreads an instruction.

## 4. `prepare.py` (fixed) — spec

1. Download + unzip the UCI archive into `artifacts/data/` if not already cached.
2. Load both CSVs (skip the metadata/license header lines), convert `"na"`→`NaN`, `class` to binary (`pos`→1, `neg`→0), cast features to float.
3. Split the 60,000-row training file into `X_train, y_train` (~80%) and `X_val, y_val` (~20%, **stratified** on the rare positive class) — this val split is what every experiment is scored against.
4. Leave `aps_failure_test_set.csv` completely untouched during the loop; reserved for the single final evaluation (§13).
5. Expose `load_splits() -> (X_train, y_train, X_val, y_val, X_test, y_test)`; cache the split to disk (parquet) so re-running doesn't re-download every time.

No imputation, scaling, or feature selection here — those are exactly what `model.py` should be free to search over.

## 5. `metric.py` (fixed) — spec

```python
def total_cost(y_true, y_pred, cost_fp=10, cost_fn=500) -> int:
    # sum(10 * FP + 500 * FN)

def full_report(y_true, y_pred, y_proba=None) -> dict:
    # returns: total_cost, fp, fn, tp, tn, recall, precision, roc_auc (if y_proba given)
```

Single source of truth for scoring; `run_experiment.py` uses it, `model.py` never redefines it.

## 6. `model.py` (agent-edited) — interface contract

The only file Codex rewrites. Fixed function signature so `run_experiment.py` can call it generically:

```python
def run(X_train, y_train, X_val, y_val) -> dict:
    """
    Free to change: imputation strategy, scaling, feature engineering on
    top of the fixed columns, class-imbalance handling (class_weight,
    SMOTE, undersampling, scale_pos_weight...), algorithm choice
    (LogisticRegression, RandomForest, XGBoost, LightGBM, a small MLP...),
    hyperparameters, and — importantly — the decision threshold applied
    to predicted probabilities before computing cost.

    Must return:
      {"y_pred": <0/1 array on X_val>,
       "y_proba": <P(pos) array on X_val, or None>,
       "notes": "<one-line description of what this experiment tried>"}
    """
```

Ship an initial **baseline implementation** in `model.py` before Codex ever touches it (e.g. median-impute + `RandomForestClassifier(class_weight="balanced")` + a threshold swept for minimum cost) so the harness is provably working, and so there's a first commit to revert to.

## 7. `AGENTS.md` — draft to hand to Codex

Codex CLI auto-loads `AGENTS.md` from the working directory on every invocation — no need to paste its contents into the prompt each call, just reference it.

```markdown
# APS Failure — AutoResearch Program

## Goal
Minimize `Total_cost = 10*FP + 500*FN` on the held-out validation split
(never the test split) by editing `model.py`. Lower is better. `model.py`
must expose `run(X_train, y_train, X_val, y_val) -> dict` per the
contract at the top of the file — do not change the function signature,
and never edit prepare.py, metric.py, or run_experiment.py (they are
read-only on purpose).

## Per-experiment protocol (do exactly this, once, per invocation)
1. Read the last 5 lines of artifacts/log.jsonl for context on what's
   already been tried.
2. State one hypothesis in a single sentence.
3. Make ONE focused change to model.py implementing it. Don't change
   five things at once.
4. Run it under a hard time budget using the OS timeout, not your own
   judgment: `timeout 60 python run_experiment.py`. If it times out or
   errors, treat this experiment as failed.
5. Read artifacts/last_result.json for the total_cost this produced.
6. Compare to the total_cost of the last committed model.py (check
   `git log -1` / `git show HEAD:artifacts/log.jsonl` if unsure).
   - If improved: `git add model.py artifacts/log.jsonl && git commit
     -m "<hypothesis> -> cost=<total_cost>"`.
   - If not improved, or the run failed: `git checkout -- model.py` to
     discard the change, so the next experiment starts from the best
     known version, not from a bad edit (hill-climbing, not random
     restarts).
7. Either way, append one line to artifacts/log.jsonl with
   {hypothesis, total_cost, kept: true/false, notes}, and commit that
   log update even on a discarded experiment (the code reverts, the
   record of having tried it should not).
8. Stop after this one experiment and exit — the outer loop will invoke
   you again for the next one.

## Notes specific to this problem
- The cost matrix is asymmetric 50:1 (missing a failure costs 50x an
  unnecessary check). Tuning the decision threshold on predicted
  probabilities is often as valuable as changing the model, and is
  nearly free to try — don't neglect it in favor of only swapping
  algorithms.
- Missing data is coded "na" and varies widely in missingness across
  the 170 features; consider imputation strategy, flag-and-impute, or
  dropping high-missingness columns as experiment ideas.
- artifacts/data/, X_test, and y_test are not available inside
  run() — do not try to load or reference the test set. It's used
  exactly once, outside this loop, at the very end.
```

## 8. `run_experiment.py` (fixed harness) — spec

1. Load cached splits via `prepare.load_splits()`.
2. Import `model.py` fresh and call `model.run(X_train, y_train, X_val, y_val)`.
3. Catch exceptions → write a failure record to `artifacts/last_result.json`, exit non-zero.
4. On success, compute `metric.full_report(...)` and write it to `artifacts/last_result.json`.

Codex invokes this itself as a shell command per `AGENTS.md` step 4 — the **`timeout 60`** prefix is what actually enforces the fixed budget (§9), not anything inside this script or trust in the agent's own pacing.

## 9. Fixed time budget

Tabular models on this data (170 columns × ~60k rows) fit in seconds to low tens-of-seconds on an ordinary CPU. Two budgets matter and are enforced independently at the OS level:

```bash
EXPERIMENT_TIME_BUDGET=60     # `timeout 60 python run_experiment.py` — one training run
CODEX_CALL_TIMEOUT=300        # `timeout 300 codex exec ...` — one full agent turn (reasoning + edits + the run above + git)
N_ITERATIONS=12               # demo default; see §11 to scale up
```

If a model can't fit + predict within the experiment budget, that's a signal to simplify — same philosophy as the original repo's fixed 5-minute window.

## 10. Local machine setup

```bash
# 1. Install Codex CLI (curl installer is the documented method; also
#    available via npm/Homebrew — check developers.openai.com/codex for
#    the current install command, CLI flags shift between releases)
curl -fsSL https://codex.openai.com/install.sh | sh
export PATH="$HOME/.codex/bin:$PATH"

# 2. Auth: use an API key for headless automation, not interactive
#    ChatGPT login (docs explicitly recommend API keys as the default
#    for automation). Put it in your shell profile or a local .env
#    (never commit it):
export CODEX_API_KEY="..."   # codex exec reads this directly

# 3. Repo + environment setup
git clone <this repo, or `git init` a fresh one>
cd aps-autoresearch
# Match the original autoresearch repo's own tooling if you like:
#   curl -LsSf https://astral.sh/uv/install.sh | sh && uv sync
# ...or a plain venv:
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # scikit-learn, xgboost, lightgbm, pandas, numpy, pyarrow

python prepare.py                 # one-time download + split, not part of the loop
chmod 444 prepare.py metric.py run_experiment.py
git add -A && git commit -m "baseline model.py + fixed harness"
```

- **Hardware:** any modern CPU is sufficient — no GPU needed for tabular models on this data. If a later experiment direction adds a neural model, that's the agent's own call to make (and its own code should check for GPU availability rather than assuming one).
- **Sandbox/approval flags for headless use:** as of Codex CLI v0.147.0 (Aug 2026), `--full-auto` is deprecated/removed — use `--sandbox workspace-write --ask-for-approval never` explicitly instead. `workspace-write` scopes file writes to the repo directory (plus temp dirs), which combined with the `chmod 444` above is a real, enforced boundary, not just an instruction Codex might ignore.
- **Model selection:** Codex CLI has a default model that changes across releases; override with `-m <model>` or `--config model=<model>` if you want a specific one. Check current docs/`codex --help` at build time rather than hardcoding a model ID here — it's a one-flag change either way.

## 11. `run_loop.sh` — the outer driver

Deliberately thin — Codex does the actual research work per §7; this script just re-invokes it once per experiment and keeps a durable log outside of git history for quick scanning.

```bash
#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"

N_ITERATIONS="${N_ITERATIONS:-12}"
CODEX_CALL_TIMEOUT="${CODEX_CALL_TIMEOUT:-300}"

for i in $(seq 1 "$N_ITERATIONS"); do
  echo "=== Iteration $i / $N_ITERATIONS ==="
  timeout "$CODEX_CALL_TIMEOUT" codex exec \
    --sandbox workspace-write \
    --ask-for-approval never \
    --ephemeral \
    --json \
    --output-last-message "artifacts/iter_${i}_summary.txt" \
    "Follow AGENTS.md's per-experiment protocol exactly once. This is iteration $i of $N_ITERATIONS." \
    >> artifacts/codex_stdout.jsonl 2>> artifacts/codex_stderr.log
  echo "--- iteration $i summary ---"
  cat "artifacts/iter_${i}_summary.txt" 2>/dev/null
done

echo "Loop complete. Best so far:"
tail -n 1 artifacts/log.jsonl
```

Run it directly in a terminal: `N_ITERATIONS=12 bash run_loop.sh`. Each iteration is a **fresh, stateless `codex exec` call** — Codex re-derives context each time from `AGENTS.md`, `git log`, and `artifacts/log.jsonl` on disk, rather than one giant continuously-growing session. This keeps per-call token cost roughly flat as the run gets longer, and makes it trivial to stop and resume (nothing is lost — state lives in git + the log file, not in an agent conversation).

For a genuinely long/overnight run, just run this in a persistent session so it survives you closing the terminal — `tmux`/`screen`, or `nohup N_ITERATIONS=300 bash run_loop.sh > run.log 2>&1 &`. No cloud session limits to work around; it runs for as long as the machine is on.

## 12. Scaling from demo to a long run

One-variable changes, no structural rework:

| Change | Effect |
|---|---|
| `N_ITERATIONS=12` → `100+` | More experiments; demo is functionally a smoke test of the harness |
| `EXPERIMENT_TIME_BUDGET` | Allows heavier models per experiment (bigger RF/XGBoost grids, an MLP) |
| `CODEX_CALL_TIMEOUT` | Raise if a reasoning-heavy hypothesis needs more agent turns per experiment |
| Run under `tmux`/`nohup` (§11) | Turns a demo run into an unattended overnight run on the same machine |
| (Optional, bigger change) Beyond one machine | Codex also ships **Codex Cloud / app Automations** for scheduled, unattended background runs off your own hardware — worth considering only if you want throughput beyond what one machine gives you (e.g. running many experiments in parallel). Not needed for the demo→100-run path. |

## 13. Final evaluation (after the loop ends)

This exists precisely because the loop never sees `X_test`/`y_test`:

1. Take the latest committed `model.py` (`git log --oneline` to confirm it's the best-cost commit), retrain it on the **full** original 60,000-row training set (train+val combined) using the same `prepare.py` cleaning.
2. Predict once on the official 16,000-row test set.
3. Report `metric.full_report(...)` — compare against the $9,920 / $10,900 / $11,480 benchmarks in §2.
4. Single, final, un-iterated evaluation — never loop against the test set, even to "double check."

## 14. Guardrails specific to Codex CLI

- `--sandbox workspace-write` (not `danger-full-access`) scopes all filesystem writes to the repo + temp dirs.
- `chmod 444` on `prepare.py` / `metric.py` / `run_experiment.py` is an *enforced* boundary, not just a written instruction — belt and suspenders with the `AGENTS.md` text.
- `--ask-for-approval never` is required for unattended runs (no human to click through prompts) — this is safe specifically because the sandbox is already scoping what unattended approval can actually do.
- OS-level `timeout` wraps both the per-experiment training run and the whole `codex exec` call, so neither a runaway model fit nor a runaway agent turn can stall the loop indefinitely.
- Cap `N_ITERATIONS` explicitly in the loop rather than "run until interrupted," so API cost stays predictable as you scale from 12 toward 100+.
- Log Codex's raw JSONL event stream (`artifacts/codex_stdout.jsonl`) in addition to the parsed summary — useful for debugging any iteration where the agent didn't follow the protocol correctly.

## 15. Deliverables checklist for the coding agent building this

- [ ] `prepare.py` — download, clean, stratified train/val split, cached test set, single `load_splits()` entry point
- [ ] `metric.py` — `total_cost()`, `full_report()`
- [ ] `model.py` — initial baseline implementation so the harness works before Codex ever touches it
- [ ] `run_experiment.py` — harness that calls `model.run()` and writes `artifacts/last_result.json`
- [ ] `AGENTS.md` — as drafted in §7
- [ ] `run_loop.sh` — the bash driver from §11
- [ ] `README.md` — install steps, how to run `run_loop.sh`, how to run the final evaluation
- [ ] `requirements.txt` (or `pyproject.toml` if using `uv`, matching the original autoresearch repo's own tooling)
- [ ] Git repo initialized, fixed files `chmod 444`'d, baseline committed
- [ ] Smoke test: manually run the baseline `model.py` once outside the loop (`python run_experiment.py`) to confirm the whole pipeline works before Codex touches anything, mirroring autoresearch's own "manually run a single training experiment" quick-start step
