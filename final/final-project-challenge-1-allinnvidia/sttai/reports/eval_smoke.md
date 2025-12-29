# Evaluation Report

## Run Config
- prediction file: `output/b_smoke.jsonl`
- split: `val`
- distance tolerance: rel=0.10, abs=0.00
- strict_task_match: True

## Accuracy
- overall_accuracy: 0.2000

| Task | Accuracy | Correct/Total |
| --- | --- | --- |
| left_right | 0.5714 | 4/7 |
| mcq | 0.0000 | 0/3 |
| count | 0.0000 | 0/7 |
| distance | 0.0000 | 0/3 |

## Failures
### left_right
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| f20376002f9a9ce347d5caedd84a24fc | right | left | mismatch |
| d206fa35b3e6fb3820826dca5c208164 | right | left | mismatch |
| 79148d5b0c128fa770e7dc676381d176 | right | left | mismatch |

### mcq
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| 4c0ef335b516b7a7067041093590450c | 5 | 0 | mismatch |
| b6891eac3c3e851a41cf688e14c301c2 | 5 | 0 | mismatch |
| 3778998d20e90e32f03e0bbff49cb707 | 1 | 0 | mismatch |

### count
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| be0c17beef6331fcfc1edfa16a711157 | 1 | 0 | mismatch |
| 62d6436a6bc6c3bf9a96dd82d6ec8f4d | 4 | 0 | mismatch |
| 664dce6f776054867e5277f9daab413b | 3 | 0 | mismatch |
| 1e022efe63a23138b3b240e2d5242cc6 | 3 | 0 | mismatch |
| 15767045e28541e80865a5278ef45b15 | 1 | 0 | mismatch |
| 9dc04f11dfc1497e04271d1195c2995b | 1 | 0 | mismatch |
| d09ebfffcdd52ec094434c4609403d57 | 4 | 0 | mismatch |

### distance
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| 9629416750ea0cb3e80b92a76e75205a | 8.66 | 0.0 | distance_tol_fail(|Δ|=8.660) |
| fe8056e6929456b3d0e7676c0b642c6a | 13.65 | 0.0 | distance_tol_fail(|Δ|=13.650) |
| b8ab4a53084e435692dae8d3a67431ae | 2.49 | 0.0 | distance_tol_fail(|Δ|=2.490) |
