# Technique Differences: baseline_val_linear_proposal_verify vs baseline_val_percentile

Sources:
- eval_baseline_val_linear_proposal_verify.json
- eval_baseline_val_percentile.json
- CHANGES.md (Phase E: depth-mode ablation; Phase J: proposal+verify)
- docs/TOOLS_AND_CAPABILITIES.md
- prompt_v4.md

## Shared setup (same between the two)
- Split: val
- Eval metric: Acc@10 for distance (distance_tol_rel=0.10, distance_tol_abs=0.00)
- Missing prediction policy: predicted_only
- Task types: left_right, count, mcq, distance
- Same evaluation tool: tools/evaluate_predictions.py

## Differences (inference-side techniques)

### 1) Depth normalization mode
- baseline_val_linear_proposal_verify:
  - Depth mode = linear normalization
  - Directly scales depth values linearly to [0,1], then to 8-bit for image input
- baseline_val_percentile:
  - Depth mode = percentile normalization
  - Uses percentile clipping (configurable low/high percentiles) before scaling
  - Intended to reduce outlier impact in depth maps

### 2) Strategy: proposal + verify vs baseline
- baseline_val_linear_proposal_verify:
  - Proposal+Verify enabled (Phase J)
  - Two-step reasoning flow:
    - Proposal stage: heuristic/deterministic proposal generation
    - Verify stage: LLM verify prompt produces the final answer
  - Adds a VERIFY_PROPOSAL prompt template (with CHECK line) to the pipeline
  - Output decision always comes from the verify stage, not the proposal
- baseline_val_percentile:
  - Baseline strategy only (single solve stage)
  - No proposal generation, no verify stage

### 3) Prompt construction changes
- baseline_val_linear_proposal_verify:
  - Uses proposal/verify prompt templates in addition to standard solve prompts
  - Includes CHECK line handling in normalizer
  - Extra prompting step for verify mode
- baseline_val_percentile:
  - Uses standard baseline prompt flow only
  - No extra proposal/verify prompts

### 4) Runtime flow & instrumentation
- baseline_val_linear_proposal_verify:
  - Additional LLM call for verify stage
  - Extra proposal/verify logging hooks (if enabled)
- baseline_val_percentile:
  - Single LLM call per sample
  - Simpler runtime flow

## Differences (expected behavioral impact)
- Proposal+Verify tends to improve robustness on formatting and reasoning consistency at the cost of extra inference time.
- Percentile depth mode modifies the depth signal distribution; it may help on datasets with depth outliers but can also degrade cues if percentile clipping is mismatched.

## Files & components tied to each technique
- Depth mode:
  - src/codex_pipeline/depth.py (normalize_depth)
  - run_baseline.py flags: --depth_mode {linear,percentile}
- Proposal+Verify:
  - src/codex_pipeline/prompt_builder.py (VERIFY_PROPOSAL template)
  - src/codex_pipeline/run_baseline.py (proposal/verify flow)
  - src/codex_pipeline/normalizer.py (CHECK line extraction)

