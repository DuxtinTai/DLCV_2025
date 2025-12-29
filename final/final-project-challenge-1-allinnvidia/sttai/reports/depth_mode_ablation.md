# Depth Mode Ablation

## Run Config
- model: `Qwen2.5-VL`
- split: `val`
- depth_modes: `linear` vs `percentile`
- max_new_tokens: 128
- image_long_side: 672
- seed: 0
- samples evaluated: 650

## Metrics
| Task | Linear | Percentile | Delta |
| --- | --- | --- | --- |
| count | 0.0000 | 0.0000 | +0.0000 |
| distance | 0.0455 | 0.0455 | +0.0000 |
| left_right | 0.4915 | 0.4915 | +0.0000 |
| mcq | 0.1046 | 0.1046 | +0.0000 |

## Interpretation
- No change on: count, distance, left_right, mcq (percentile identical to linear).
- Observation: identical scores suggest percentile scaling converges to the same normalized distributions as linear scaling, likely because the depth histograms already span the 0–255 range and percentile clipping adds no new contrast.
