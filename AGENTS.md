# APS Failure — AutoResearch Program

## Goal and fixed contract

Minimize `Total_cost = 10*FP + 500*FN` on the held-out validation split. Lower is better. Never use the official test split during research.

Edit only `model.py`. It must preserve both public functions documented at the top of that file: `run(X_train, y_train, X_val, y_val) -> dict` for validation and `fit_final(X_full, y_full, X_test, threshold) -> dict` for the one-time label-blind final evaluation. Never edit `prepare.py`, `metric.py`, `run_experiment.py`, `final_evaluation.py`, `scripts/`, `run_loop.sh`, tests, or the data/cache files.

## Per-experiment protocol

Do this exactly once per invocation:

1. Read the last five non-empty lines of `artifacts/log.jsonl`. The best cost is the minimum `total_cost` among entries where `kept` is true.
2. State one hypothesis in one sentence.
3. Make one focused change to `model.py`. Do not bundle unrelated model, preprocessing, and threshold changes.
4. Run exactly one timed validation experiment: `python scripts/run_experiment_once.py`. A nonzero exit, timeout, or `status` other than `ok` is a failed experiment. Do not rerun it in this invocation.
5. Read `artifacts/last_result.json` and compare its `total_cost` with the best kept cost from step 1.
6. Record and resolve the attempt:
   - If successful and strictly improved, run `python scripts/log_attempt.py --hypothesis "<hypothesis>" --kept`, then `git add model.py artifacts/log.jsonl && git commit -m "<short hypothesis> -> cost=<total_cost>"`.
   - Otherwise, first restore only the candidate with `git restore --source=HEAD -- model.py`. Then run `python scripts/log_attempt.py --hypothesis "<hypothesis>" --discarded --notes "<brief outcome>"`, and commit only the durable record with `git add artifacts/log.jsonl && git commit -m "Log discarded experiment: <short hypothesis>"`.
7. Confirm that `git status --short` shows no unintended changes. Stop and exit after summarizing the hypothesis, cost or failure, previous best, and kept/discarded decision.

Do not install packages, change dependency files, access the network, amend/rewrite history, or delete experiment records during an iteration.

## Problem-specific research guidance

- A false negative costs 50 times a false positive. Decision-threshold changes are cheap and often high leverage.
- Missingness varies substantially across the 170 numeric features. Imputation, missing indicators, and high-missingness feature handling are useful focused directions.
- Class weighting, sampling, tree/boosting parameters, feature transformations, and probability calibration are valid research directions when changed one at a time.
- The official test features and labels are intentionally absent from the `run()` arguments. Do not import `prepare`, inspect `artifacts/data`, or otherwise access the test split.
- Keep the experiment deterministic by setting random seeds and avoid models that cannot finish inside `EXPERIMENT_TIME_BUDGET` (60 seconds by default).

