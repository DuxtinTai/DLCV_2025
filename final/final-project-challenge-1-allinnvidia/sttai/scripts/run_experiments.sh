#!/usr/bin/env bash
set -euo pipefail

# Default to GPU0 + INT8 unless explicitly overridden.
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${QUANT_MODE:=8bit}"
export CUDA_VISIBLE_DEVICES QUANT_MODE

# Optional conda activation helper (set RUNNER_USE_CONDA=1 to enable)
RUNNER_USE_CONDA=${RUNNER_USE_CONDA:-0}
if [[ "${RUNNER_USE_CONDA}" == "1" ]]; then
  if command -v conda >/dev/null 2>&1; then
    if [[ "${CONDA_DEFAULT_ENV:-}" != "final" ]]; then
      set +u
      # shellcheck disable=SC1090
      eval "$(conda shell.bash hook)"
      conda activate final >/dev/null 2>&1 || true
      set -u
    fi
    unset PYTHONNOUSERSITE
  fi
fi

# Default knobs (export to override)
DATA_ROOT=${DATA_ROOT:-dataset/DLCV_Final1}
SPLIT=${SPLIT:-val}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-32}
MODE=${MODE:-}
FORCE_ROUTING=${FORCE_ROUTING:-1}
PROPOSAL_VERIFY=${PROPOSAL_VERIFY:-0}
DEPTH_MODE=${DEPTH_MODE:-linear}
DEBUG_DIR=${DEBUG_DIR:-}
DEBUG_SAVE_K=${DEBUG_SAVE_K:-0}
DEBUG_SAVE_ON_FAIL=${DEBUG_SAVE_ON_FAIL:-0}
DEBUG_SAVE_IMAGES=${DEBUG_SAVE_IMAGES:-0}
DIST_TOL_REL=${DIST_TOL_REL:-0.10}
DIST_TOL_ABS=${DIST_TOL_ABS:-0.00}
DIST_METRIC=${DIST_METRIC:-acc10}
OUT_DIR=${OUT_DIR:-output}
REP_DIR=${REP_DIR:-reports}
MAX_SAMPLES=${MAX_SAMPLES:-}
RETRY_N=${RETRY_N:-0}
RETRY_SLEEP=${RETRY_SLEEP:-30}
PYTHON=${PYTHON:-python}
SKIP_BAD=${SKIP_BAD:-0}
BAD_LOG=${BAD_LOG:-}
MAX_SKIP=${MAX_SKIP:-0}
MAX_SKIP_RATIO=${MAX_SKIP_RATIO:-0}
SKIP_ERROR_TYPES=${SKIP_ERROR_TYPES:-}
PRINT_SKIP_SUMMARY=${PRINT_SKIP_SUMMARY:-}
MISSING_POLICY=${MISSING_POLICY:-predicted_only}

# ---------------------------------------------------------------------------
# Flag reference (argument effects)
#   run_baseline.py
#     --max_samples        limit streamed samples (smoke tests)
#     --max_new_tokens     decoder budget per sample (default 128)
#     --depth_mode         pick linear (depth/255) vs percentile scaling
#     --debug_dir          enabling debug writes samples/<id>/ artifacts
#     --debug_save_k       cap debug folders (default 0 = off)
#     --debug_save_on_fail include failures beyond k (parse errors)
#     --debug_save_images  also dump RGB/depth PNGs (off by default)
#     --skip_bad_samples   opt-in per-sample skipping when data is corrupted
#       Additional controls: --bad_sample_log, --max_skip, --max_skip_ratio,
#       --skip_error_types, --print_skip_summary/--no-print_skip_summary.
#   tools/evaluate_predictions.py
#     Uses strict task matching and tolerance tol = max(DIST_TOL_ABS,
#       DIST_TOL_REL * max(|gt|, 1e-9)); DIST_TOL_REL=0.10 implements Acc@10.
#       Missing prediction policy selectable via MISSING_POLICY env variable
#       (predicted_only vs count_as_wrong) with coverage reported either way.
#   Reliability knobs
#     RETRY_N / RETRY_SLEEP : automatically retry failed commands up to N times
#       (sleeping RETRY_SLEEP seconds between attempts). Defaults keep retries off.
# Targets below list expected artifacts for traceability.
# ---------------------------------------------------------------------------

usage() {
  cat <<'USAGE'
Usage: scripts/run_experiments.sh <target>
Targets:
  help                     Show this message + overrides
  baseline_smoke           20-sample val run with debug capped at 3 folders
  baseline_full_linear     Full val (linear depth) + evaluator
  baseline_full_linear_proposal_verify Full val (linear depth) + proposal verify
  baseline_full_linear_v4_plus Full val (linear depth) + v4+ compare report
  baseline_full_percentile Full val (percentile depth) + evaluator
  depth_ablation           Summarize depth mode metrics
  eval_only                Evaluate existing JSONL (requires PRED_JSONL)
  lint_prompts             Check prompt_v3 contract on saved samples
  sanitize_and_verify      Regenerate sanitized split and prove semantics

Common env overrides: DATA_ROOT, SPLIT, MAX_NEW_TOKENS, DEPTH_MODE,
  DEBUG_DIR/DEBUG_SAVE_K/DEBUG_SAVE_ON_FAIL/DEBUG_SAVE_IMAGES,
  DIST_TOL_REL, DIST_TOL_ABS, DIST_METRIC, OUT_DIR, REP_DIR, PYTHON, MODE,
  FORCE_ROUTING, PROPOSAL_VERIFY,
  RUNNER_USE_CONDA, RETRY_N, RETRY_SLEEP,
  SKIP_BAD/BAD_LOG/MAX_SKIP/MAX_SKIP_RATIO/SKIP_ERROR_TYPES/PRINT_SKIP_SUMMARY,
  MISSING_POLICY.
USAGE
}

run_cmd() {
  local attempt=0
  local max="${RETRY_N}"
  local delay="${RETRY_SLEEP}"
  while true; do
    if "$@"; then
      return 0
    fi
    if (( max == 0 || attempt >= max )); then
      return 1
    fi
    attempt=$((attempt + 1))
    echo "[run_experiments] Command failed (attempt ${attempt}/${max}); retrying in ${delay}s..." >&2
    sleep "${delay}"
  done
}

ensure_pred_env() {
  if [[ -z "${PRED_JSONL:-}" ]]; then
    echo "PRED_JSONL must be set for eval_only" >&2
    exit 1
  fi
}

evaluate_predictions() {
  local pred=$1
  local report=$2
  local metrics=$3
  run_cmd "${PYTHON}" tools/evaluate_predictions.py \
    --root "${DATA_ROOT}" \
    --split "${SPLIT}" \
    --pred_jsonl "${pred}" \
    --out_report "${report}" \
    --out_metrics "${metrics}" \
    --distance_tol_rel "${DIST_TOL_REL}" \
    --distance_tol_abs "${DIST_TOL_ABS}" \
    --distance_metric "${DIST_METRIC}" \
    --missing_pred_policy "${MISSING_POLICY}"
}

run_baseline() {
  local depth_mode=$1
  shift || true
  local extra=("$@")
  local args=(
    "${PYTHON}" run_baseline.py
    --root "${DATA_ROOT}"
    --split "${SPLIT}"
    --depth_mode "${depth_mode}"
    --max_new_tokens "${MAX_NEW_TOKENS}"
    --output "${OUT_JSONL}"
    --metrics "${OUT_METRICS}"
  )
  if [[ -n "${MODE}" ]]; then
    args+=(--mode "${MODE}")
  fi
  if [[ "${FORCE_ROUTING}" == "1" ]]; then
    args+=(--force_routing)
  else
    args+=(--no-force_routing)
  fi
  if [[ -n "${MAX_SAMPLES:-}" ]]; then
    args+=(--max_samples "${MAX_SAMPLES}")
  fi
  if [[ "${PROPOSAL_VERIFY}" == "1" ]]; then
    args+=(--use_proposal_verify)
  fi
  if [[ -n "${DEBUG_DIR}" ]]; then
    args+=(--debug_dir "${DEBUG_DIR}" --debug_save_k "${DEBUG_SAVE_K}")
    if [[ "${DEBUG_SAVE_ON_FAIL}" == "1" ]]; then
      args+=(--debug_save_on_fail)
    fi
    if [[ "${DEBUG_SAVE_IMAGES}" == "1" ]]; then
      args+=(--debug_save_images)
    fi
  fi
  if [[ "${SKIP_BAD}" == "1" ]]; then
    args+=(--skip_bad_samples)
    if [[ -n "${BAD_LOG}" ]]; then
      args+=(--bad_sample_log "${BAD_LOG}")
    fi
    if [[ "${MAX_SKIP}" != "0" ]]; then
      args+=(--max_skip "${MAX_SKIP}")
    fi
    if [[ "${MAX_SKIP_RATIO}" != "0" ]]; then
      args+=(--max_skip_ratio "${MAX_SKIP_RATIO}")
    fi
    if [[ -n "${SKIP_ERROR_TYPES}" ]]; then
      args+=(--skip_error_types "${SKIP_ERROR_TYPES}")
    fi
    if [[ -n "${PRINT_SKIP_SUMMARY}" ]]; then
      if [[ "${PRINT_SKIP_SUMMARY}" == "1" ]]; then
        args+=(--print_skip_summary)
      elif [[ "${PRINT_SKIP_SUMMARY}" == "0" ]]; then
        args+=(--no-print_skip_summary)
      fi
    fi
  fi
  if (( ${#extra[@]} )); then
    args+=("${extra[@]}")
  fi
  echo "Running: ${args[*]}"
  run_cmd "${args[@]}"
}

run_depth_ablation() {
  run_cmd "${PYTHON}" tools/report_depth_ablation.py \
    --linear_metrics "${OUT_DIR}/baseline_val_linear_metrics.json" \
    --percentile_metrics "${OUT_DIR}/baseline_val_percentile_metrics.json" \
    --out "${REP_DIR}/depth_mode_ablation.md"
}

run_eval_only() {
  ensure_pred_env
  local report=${EVAL_REPORT:-"${REP_DIR}/eval_${SPLIT}_${DEPTH_MODE}.md"}
  local metrics=${EVAL_METRICS:-"${OUT_DIR}/eval_${SPLIT}_${DEPTH_MODE}.json"}
  evaluate_predictions "${PRED_JSONL}" "${report}" "${metrics}"
}

run_lint_prompts() {
  local samples_dir=${DEBUG_DIR:-samples}
  run_cmd "${PYTHON}" tools/lint_prompt_contract.py \
    --samples_dir "${samples_dir}" \
    --prompt_contract prompt_v3.md \
    --out "${REP_DIR}/prompt_contract_report.md"
}

run_sanitize_and_verify() {
  run_cmd "${PYTHON}" tools/sanitize_split.py \
    --root "${DATA_ROOT}" \
    --split train_sample \
    --output "${OUT_DIR}/train_sample_sanitized.jsonl"
  run_cmd "${PYTHON}" tools/verify_sanitize_rle.py \
    --root "${DATA_ROOT}" \
    --split train_sample \
    --k 50 \
    --seed 0 \
    --out "${REP_DIR}/sanitize_regression.md"
}

TARGET=${1:-help}
case "${TARGET}" in
  help)
    usage
    ;;
  baseline_smoke)
    # Outputs: ${OUT_DIR}/b_smoke.jsonl, ${OUT_DIR}/b_smoke_metrics.json, <=3 samples folders.
    prev_tokens=${MAX_NEW_TOKENS}
    prev_debug_dir=${DEBUG_DIR}
    prev_debug_k=${DEBUG_SAVE_K}
    prev_debug_fail=${DEBUG_SAVE_ON_FAIL}
    prev_debug_img=${DEBUG_SAVE_IMAGES}
    prev_split=${SPLIT}
    prev_max_samples=${MAX_SAMPLES:-}
    SPLIT=val
    MAX_SAMPLES=20
    MAX_NEW_TOKENS=32
    DEBUG_DIR=${DEBUG_DIR:-samples}
    DEBUG_SAVE_K=3
    OUT_JSONL="${OUT_DIR}/b_smoke.jsonl"
    OUT_METRICS="${OUT_DIR}/b_smoke_metrics.json"
    run_baseline "${DEPTH_MODE}"
    MAX_NEW_TOKENS=${prev_tokens}
    DEBUG_DIR=${prev_debug_dir}
    DEBUG_SAVE_K=${prev_debug_k}
    DEBUG_SAVE_ON_FAIL=${prev_debug_fail}
    DEBUG_SAVE_IMAGES=${prev_debug_img}
    MAX_SAMPLES=${prev_max_samples}
    SPLIT=${prev_split}
    ;;
  baseline_full_linear)
    # Outputs: baseline_val_linear jsonl + metrics, eval report/json.
    prev_debug_dir=${DEBUG_DIR}
    MAX_SAMPLES=
    DEBUG_DIR=
    if [[ "${SPLIT}" == "val" ]]; then
      OUT_JSONL="${OUT_DIR}/baseline_val_linear.jsonl"
      OUT_METRICS="${OUT_DIR}/baseline_val_linear_metrics.json"
      eval_report="${REP_DIR}/eval_baseline_val_linear.md"
      eval_metrics="${OUT_DIR}/eval_baseline_val_linear.json"
    else
      OUT_JSONL="${OUT_DIR}/baseline_${SPLIT}_linear.jsonl"
      OUT_METRICS="${OUT_DIR}/baseline_${SPLIT}_linear_metrics.json"
      eval_report="${REP_DIR}/eval_${SPLIT}_linear.md"
      eval_metrics="${OUT_DIR}/eval_${SPLIT}_linear.json"
    fi
    run_baseline linear
    DEBUG_DIR=${prev_debug_dir}
    evaluate_predictions "${OUT_JSONL}" "${eval_report}" "${eval_metrics}"
    ;;
  baseline_full_linear_proposal_verify)
    prev_debug_dir=${DEBUG_DIR}
    prev_proposal=${PROPOSAL_VERIFY}
    MAX_SAMPLES=
    DEBUG_DIR=
    PROPOSAL_VERIFY=1
    if [[ "${SPLIT}" == "val" ]]; then
      OUT_JSONL="${OUT_DIR}/baseline_val_linear_proposal_verify.jsonl"
      OUT_METRICS="${OUT_DIR}/baseline_val_linear_proposal_verify_metrics.json"
      eval_report="${REP_DIR}/eval_baseline_val_linear_proposal_verify.md"
      eval_metrics="${OUT_DIR}/eval_baseline_val_linear_proposal_verify.json"
    else
      OUT_JSONL="${OUT_DIR}/baseline_${SPLIT}_linear_proposal_verify.jsonl"
      OUT_METRICS="${OUT_DIR}/baseline_${SPLIT}_linear_proposal_verify_metrics.json"
      eval_report="${REP_DIR}/eval_${SPLIT}_linear_proposal_verify.md"
      eval_metrics="${OUT_DIR}/eval_${SPLIT}_linear_proposal_verify.json"
    fi
    run_baseline linear
    DEBUG_DIR=${prev_debug_dir}
    PROPOSAL_VERIFY=${prev_proposal}
    evaluate_predictions "${OUT_JSONL}" "${eval_report}" "${eval_metrics}"
    ;;
  baseline_full_linear_v4_plus)
    prev_debug_dir=${DEBUG_DIR}
    prev_split=${SPLIT}
    MAX_SAMPLES=
    DEBUG_DIR=
    SPLIT=val
    OUT_JSONL="${OUT_DIR}/baseline_val_linear_v4_plus.jsonl"
    OUT_METRICS="${OUT_DIR}/baseline_val_linear_v4_plus_metrics.json"
    eval_report="${REP_DIR}/eval_baseline_val_linear_v4_plus.md"
    eval_metrics="${OUT_DIR}/eval_baseline_val_linear_v4_plus.json"
    run_baseline linear
    DEBUG_DIR=${prev_debug_dir}
    evaluate_predictions "${OUT_JSONL}" "${eval_report}" "${eval_metrics}"
    before_jsonl=${BEFORE_JSONL:-${OUT_DIR}/baseline_val_linear.jsonl}
    before_metrics=""
    before_report=""
    if [[ -f "${before_jsonl}" ]]; then
      before_report="${REP_DIR}/eval_baseline_val_linear_before.md"
      before_metrics="${OUT_DIR}/eval_baseline_val_linear_before.json"
      evaluate_predictions "${before_jsonl}" "${before_report}" "${before_metrics}"
    else
      before_jsonl=""
    fi
    run_cmd "${PYTHON}" tools/report_v4_plus.py \
      --before_jsonl "${before_jsonl}" \
      --after_jsonl "${OUT_JSONL}" \
      --before_metrics "${before_metrics}" \
      --after_metrics "${eval_metrics}" \
      --out "${REP_DIR}/compare_v4_plus.md"
    SPLIT=${prev_split}
    ;;
  baseline_full_percentile)
    # Outputs: baseline_val_percentile jsonl + metrics, eval report/json.
    prev_debug_dir=${DEBUG_DIR}
    MAX_SAMPLES=
    DEBUG_DIR=
    if [[ "${SPLIT}" == "val" ]]; then
      OUT_JSONL="${OUT_DIR}/baseline_val_percentile.jsonl"
      OUT_METRICS="${OUT_DIR}/baseline_val_percentile_metrics.json"
      eval_report="${REP_DIR}/eval_baseline_val_percentile.md"
      eval_metrics="${OUT_DIR}/eval_baseline_val_percentile.json"
    else
      OUT_JSONL="${OUT_DIR}/baseline_${SPLIT}_percentile.jsonl"
      OUT_METRICS="${OUT_DIR}/baseline_${SPLIT}_percentile_metrics.json"
      eval_report="${REP_DIR}/eval_${SPLIT}_percentile.md"
      eval_metrics="${OUT_DIR}/eval_${SPLIT}_percentile.json"
    fi
    run_baseline percentile --percentile_low 1.0 --percentile_high 99.0
    DEBUG_DIR=${prev_debug_dir}
    evaluate_predictions "${OUT_JSONL}" "${eval_report}" "${eval_metrics}"
    ;;
  depth_ablation)
    run_depth_ablation
    ;;
  eval_only)
    run_eval_only
    ;;
  lint_prompts)
    run_lint_prompts
    ;;
  sanitize_and_verify)
    run_sanitize_and_verify
    ;;
  *)
    echo "Unknown target: ${TARGET}" >&2
    usage
    exit 1
    ;;
esac
