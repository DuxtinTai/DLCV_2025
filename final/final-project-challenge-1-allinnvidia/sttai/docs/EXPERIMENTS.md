# Experiment Runner

Use `scripts/run_experiments.sh <target>` from the repo root to run the common
pipelines documented in the Qwen2 canvas. The script enforces strict bash
(`set -euo pipefail`) and exposes every Phase-A–F capability via named targets.
Set `RUNNER_USE_CONDA=1` if you explicitly want the script to activate the
`final` conda env on your behalf; otherwise it respects the current shell env.

- `baseline_smoke` — 20-sample val smoke test with debug dumps capped at 3.
- `baseline_full_linear` — full val inference (`depth_mode=linear`) plus
  `tools/evaluate_predictions.py` (Acc@10).
- `baseline_full_percentile` — same but `depth_mode=percentile`.
- `depth_ablation` — generate `reports/depth_mode_ablation.md`.
- `eval_only` — score an existing jsonl (requires `PRED_JSONL`).
- `lint_prompts` — run the prompt contract linter on `samples/*`.
- `sanitize_and_verify` — regenerate the sanitized split and verify RLE semantics.

Targets honor `SPLIT` (default `val`), so you can point the same recipes at `train_sample`,
`train_sample_sanitized`, etc. For fragile splits (e.g., `train_sample_sanitized`), set
`SKIP_BAD=1 BAD_LOG=logs/bad_samples.jsonl` to keep inference moving past corrupt RGB/depth/RLE
entries without mutating the dataset.

## Common overrides

Environment variables let you change inputs without touching Python:

| Variable | Default | Effect |
| --- | --- | --- |
| `DATA_ROOT` | `dataset/DLCV_Final1` | Dataset root folder |
| `SPLIT` | `val` | Split passed to runners/evaluator (except smoke which forces `val`) |
| `MAX_NEW_TOKENS` | `128` | Decoder budget for baseline runs |
| `DEPTH_MODE` | `linear` | Depth normalization used for baseline_smoke |
| `DEBUG_DIR` | _empty_ | Set to `samples` to enable saver |
| `DEBUG_SAVE_K` | `0` | Max debug folders |
| `DEBUG_SAVE_ON_FAIL` | `0` | Set to `1` to capture failures |
| `DEBUG_SAVE_IMAGES` | `0` | Set to `1` only if images needed |
| `DIST_TOL_REL` | `0.10` | Relative tolerance for Acc@10 |
| `DIST_TOL_ABS` | `0.00` | Absolute tolerance for near-zero distances |
| `OUT_DIR` | `output` | Destination for jsonl/metrics |
| `REP_DIR` | `reports` | Destination for markdown reports |
| `RUNNER_USE_CONDA` | `0` | Set to `1` to re-activate the `final` conda env inside the script |
| `RETRY_N` | `0` | Automatically retry failed commands up to N times |
| `RETRY_SLEEP` | `30` | Seconds to wait between retries |
| `PIPELINE_LOG` | `0` | When `1`, emit coarse events to `logs/pipeline.log` |
| `SKIP_BAD` | `0` | Set to `1` to enable per-sample skipping (training health) |
| `BAD_LOG` | _empty_ | Optional JSONL log (`logs/bad_samples.jsonl`) of skipped entries |
| `MAX_SKIP` | `0` | Abort once this many samples were skipped (0 = unlimited) |
| `MAX_SKIP_RATIO` | `0` | Abort if skipped / processed exceeds this ratio (0 = unlimited) |
| `SKIP_ERROR_TYPES` | _empty_ | Optional comma-separated subset of stages (`rgb_load,...`) to skip |
| `PRINT_SKIP_SUMMARY` | _empty_ | Force (1) or suppress (0) the end-of-run skip summary |
| `MISSING_POLICY` | `predicted_only` | Evaluator policy passed as `--missing_pred_policy` |

Example:

```bash
MAX_NEW_TOKENS=64 DEBUG_DIR=samples DEBUG_SAVE_K=2 \
  bash scripts/run_experiments.sh baseline_smoke
```
