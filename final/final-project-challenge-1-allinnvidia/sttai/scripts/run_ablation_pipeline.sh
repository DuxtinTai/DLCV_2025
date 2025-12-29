#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

echo "[pipeline] val baseline..."
bash scripts/run_experiments.sh baseline_full_linear

echo "[pipeline] val proposal-verify..."
bash scripts/run_experiments.sh baseline_full_linear_proposal_verify

echo "[pipeline] test baseline..."
SPLIT=test bash scripts/run_experiments.sh baseline_full_linear

echo "[pipeline] test proposal-verify..."
SPLIT=test bash scripts/run_experiments.sh baseline_full_linear_proposal_verify

echo "[pipeline] generate ablation report..."
python tools/report_ablation_study.py \
  --val_baseline output/eval_baseline_val_linear.json \
  --val_proposal output/eval_baseline_val_linear_proposal_verify.json \
  --test_baseline output/eval_test_linear.json \
  --test_proposal output/eval_test_linear_proposal_verify.json \
  --out reports/ablation_study.md

echo "[pipeline] done: reports/ablation_study.md"
