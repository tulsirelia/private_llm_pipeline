# Evaluation Results

This directory stores JSON output files from each evaluation run.

Files are named with a timestamp:
- `dataset_eval_YYYYMMDD_HHMMSS.json`  — AI4Privacy + CoNLL-2003 results
- `synthetic_eval_YYYYMMDD_HHMMSS.json` — Synthetic / Faker results

These files are auto-generated when you run:
    python -m evaluation.dataset_eval
    python -m evaluation.synthetic_eval
