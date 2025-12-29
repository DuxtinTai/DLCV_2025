# Tools & Capabilities Overview

## 0. Big Picture
- **Dataset → Inference:** `run_baseline.py` streams JSON entries (no caching), loads RGB+depth, builds prompts per `prompt_v3.md`, and queries Qwen2.5-VL.
- **Debug & Inspection:** Optional debug saver captures per-sample artifacts (meta/prompt/output) when explicitly enabled.
- **Evaluation:** `tools/evaluate_predictions.py` compares normalized predictions against ground truth with Acc@10 distance tolerance.
- **Ablation:** Depth-mode + strategy reports summarize metrics across runs via `tools/report_depth_ablation.py` / `tools/report_strategy_ablation.py`.
- **Reporting:** Markdown summaries stored under `reports/` for prompt lint, evaluation, sanitizer regression, and ablations.

## 1. Environment & Health Checks
- `tools/check_env.py`
  - Phase: Environment Gate (Phase A)
  - Use to confirm Python/Torch/Transformers/CUDA versions and Qwen import before any GPU job.
  - Outputs console summary only; no files.

## 2. Inference Pipeline
- `run_baseline.py`
  - Phase: Phase-1 baseline inference.
  - Supported strategies (config `mode` / `log_strategy`): `baseline` (current default). Future phases may extend to `cot`, `debate`, `verify` via the same runner.
  - Key flags: `--max_samples`, `--max_new_tokens`, `--depth_mode {linear,percentile}`, `--percentile_low/high`.
  - Debug flags (all opt-in, default OFF): `--debug_dir`, `--debug_save_k`, `--debug_save_on_fail`, `--debug_save_images` (expensive RGB+depth dumps).
  - Reliability flags (opt-in): `--skip_bad_samples`, `--bad_sample_log`, `--max_skip`, `--max_skip_ratio`, `--skip_error_types`, `--print_skip_summary/--no-print_skip_summary` to continue past corrupt RGB/depth/RLE entries without touching dataset files.
  - Optional coarse logging: set `PIPELINE_LOG=1` to emit JSONL events to `logs/pipeline.log` (run_start/inference/final summary).
  - Outputs: prediction JSONL (`output/*.jsonl`) + metrics JSON (`output/*_metrics.json`).

## 3. Debug & Inspection
- `src/codex_pipeline/debug_saver.py`
  - Phase: Phase B.
  - Automatically saves `{sample_id}/meta.json, region_table.txt, prompt.txt, raw_output.txt, normalized.json` (plus RGB/depth when enabled) under the configured `--debug_dir`.
  - Honors global cap `--debug_save_k` and `--debug_save_on_fail`.
- `tools/lint_prompt_contract.py`
  - Phase: Phase C.
  - Verifies `samples/*/prompt.txt` blocks match `prompt_v3.md` order (TASK_TYPE → ... → IMAGES) and includes both RGB/DEPTH markers.
  - Output: `reports/prompt_contract_report.md` summarizing pass/fail counts and sample excerpts.

## 4. Dataset Repair & Validation
- `tools/scan_split_health.py`
  - Phase: Phase G preflight.
  - Streams any split (JSON array or JSONL) with reservoir sampling, attempts RGB/depth loads plus RLE decoding + region feature computation, and reports per-failure-type counts.
  - Outputs: `reports/<split>_health.md` + `.json` for machine-readable summaries.
- `tools/sanitize_split.py`
  - Streams the giant JSON array (latin-1) and writes newline JSON (`*_sanitized.jsonl`) without altering RLE semantics.
- `tools/verify_sanitize_rle.py`
  - Phase: Phase D guardrail.
  - Samples entries pre/post sanitization, decodes RLE masks, and compares pixel areas to ensure semantic integrity.
  - Output: `reports/sanitize_regression.md` with decode success, match rates, and example diffs.

## 5. Evaluation & Metrics
- `tools/evaluate_predictions.py`
  - Phase: Phase E evaluation.
  - Inputs: dataset split JSON + prediction JSONL.
  - Scoring rules: strict task match, string equality for `left_right/mcq/count`, Acc@10 for `distance` where tolerance = `max(distance_tol_abs, distance_tol_rel * max(|gt|, 1e-9))` (defaults 0.00 / 0.10).
  - Coverage + missing-pred policy: reports `coverage`, `accuracy_on_predicted`, `accuracy_with_missing_as_wrong`, and selects `overall_accuracy` using `--missing_pred_policy` (`predicted_only` default, `count_as_wrong` optional).
  - Outputs: metrics JSON (`output/eval_*.json`) + Markdown report (`reports/eval_*.md`). Optional logging emits `eval_start/eval_end/final_summary` when `PIPELINE_LOG=1`.

## 6. Ablation & Comparison
- `tools/report_depth_ablation.py`
  - Phase: Phase E follow-up.
  - Reads linear + percentile metrics and emits `reports/depth_mode_ablation.md` with per-task deltas.
- `tools/report_strategy_ablation.py`
  - NEW (Part D).
  - Accepts multiple eval metrics JSONs, infers strategy names (baseline/cot/debate/verify, or filename fallback), and writes `reports/strategy_ablation.md` with overall/per-task accuracy table, warnings for config mismatches, and brief interpretation notes.

## 7. Experiment Orchestration
- `scripts/run_experiments.sh`
  - Targets: `baseline_smoke`, `baseline_full_linear`, `baseline_full_percentile`, `depth_ablation`, `eval_only`, `lint_prompts`, `sanitize_and_verify`.
  - Debug artifacts OFF by default; `baseline_smoke` enables `--debug_dir samples` with `DEBUG_SAVE_K=3` cap. Skip controls wired via env (`SKIP_BAD`, `BAD_LOG`, `MAX_SKIP`, `MAX_SKIP_RATIO`, `SKIP_ERROR_TYPES`, `PRINT_SKIP_SUMMARY`).
  - `RUNNER_USE_CONDA=1` optionally re-activates the `final` conda env before execution.
  - Reliability knobs: `RETRY_N` / `RETRY_SLEEP` retry failed commands without touching Python.
  - Optional run logging: set `PIPELINE_LOG=1` before invoking to capture run-level events.

## 8. Typical Workflows
- **“I changed a prompt”** → run `baseline_smoke` (quick sanity + debug artifacts), then `lint_prompts` to ensure the contract still matches `prompt_v3.md`.
- **“I want to compare strategies”** → run each strategy config through `run_baseline.py` + `tools/evaluate_predictions.py`, then feed the resulting `output/eval_*.json` files to `tools/report_strategy_ablation.py` for a consolidated table (optionally combine with `depth_ablation`).
- **“I want to inspect failures”** → enable debug saver (`DEBUG_DIR=samples DEBUG_SAVE_K=N`) during inference, then open the generated sample folders and cross-check linter + evaluation reports for targeted triage.
- **“Train split keeps breaking”** → run `tools/scan_split_health.py` (fast integrity scan) to list failure types and sample IDs, then re-run inference with `SKIP_BAD=1 BAD_LOG=logs/bad_samples.jsonl` to bypass those records without touching the dataset.
