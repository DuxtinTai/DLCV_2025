# Evaluation Report

## Run Config
- prediction file: `output/baseline_val_linear.jsonl`
- split: `val`
- distance tolerance: rel=0.10, abs=0.00
- strict_task_match: True
- coverage: 0.0127
- missing_pred_policy: predicted_only

## Accuracy
- overall_accuracy: 0.1250
- accuracy_on_predicted: 0.1250
- accuracy_with_missing_as_wrong: 0.0016

| Task | Accuracy | Correct/Total |
| --- | --- | --- |
| left_right | 0.3333 | 1/3 |
| mcq | 0.0000 | 0/0 |
| count | 0.0000 | 0/3 |
| distance | 0.0000 | 0/2 |

## Failures
### left_right
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| f20376002f9a9ce347d5caedd84a24fc | right | left | mismatch |
| d206fa35b3e6fb3820826dca5c208164 | right | left | mismatch |

### mcq
- No failures recorded.

### count
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| be0c17beef6331fcfc1edfa16a711157 | 1 | 0 | mismatch |
| 62d6436a6bc6c3bf9a96dd82d6ec8f4d | 4 | 0 | mismatch |
| 664dce6f776054867e5277f9daab413b | 3 | 0 | mismatch |

### distance
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| 9629416750ea0cb3e80b92a76e75205a | 8.66 | 0.0 | distance_tol_fail(|Δ|=8.660) |
| fe8056e6929456b3d0e7676c0b642c6a | 13.65 | 0.0 | distance_tol_fail(|Δ|=13.650) |
