# Evaluation Report

## Run Config
- prediction file: `output/baseline_val_linear_proposal_verify.jsonl`
- split: `val`
- distance tolerance: rel=0.10, abs=0.00
- strict_task_match: True
- coverage: 1.0000
- missing_pred_policy: predicted_only

## Accuracy
- overall_accuracy: 0.3937
- accuracy_on_predicted: 0.3937
- accuracy_with_missing_as_wrong: 0.3937

| Task | Accuracy | Correct/Total |
| --- | --- | --- |
| left_right | 0.9942 | 171/172 |
| mcq | 0.1007 | 15/149 |
| count | 0.2390 | 38/159 |
| distance | 0.1600 | 24/150 |

## Failures
### left_right
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| 2c89daf17c082c148b1823f3de551b09 | right | left | mismatch |

### mcq
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| 4c0ef335b516b7a7067041093590450c | 5 | 2 | mismatch |
| b6891eac3c3e851a41cf688e14c301c2 | 5 | 0 | mismatch |
| fe1ea9b2a9f2bfe4cb7bf7d7d60715a4 | 4 | 0 | mismatch |
| 972417cde039cb0a9821824a78487c4e | 12 | 3 | mismatch |
| 508707f3a5d2a9626b81b633fc51c1bd | 1 | (none) | task_mismatch(pred=left_right, gt=mcq) |
| aacdec511507bee38df5d28cc72843a6 | 5 | 0 | mismatch |
| 5c2109524b332002ac61b4183c2b5ce7 | 3 | 0 | mismatch |
| eb3e0938d3d637b46c1ed9fa8795a625 | 5 | 2 | mismatch |
| cd5acc3fcfd01b901b12776127b84eb0 | 2 | (none) | task_mismatch(pred=left_right, gt=mcq) |
| e9bd4537567a820d8e47c036c331f8da | 1 | 0 | mismatch |

### count
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| be0c17beef6331fcfc1edfa16a711157 | 1 | 5 | mismatch |
| 62d6436a6bc6c3bf9a96dd82d6ec8f4d | 4 | 10 | mismatch |
| 664dce6f776054867e5277f9daab413b | 3 | (none) | task_mismatch(pred=left_right, gt=count) |
| 1e022efe63a23138b3b240e2d5242cc6 | 3 | 6 | mismatch |
| 15767045e28541e80865a5278ef45b15 | 1 | 7 | mismatch |
| 9dc04f11dfc1497e04271d1195c2995b | 1 | 2 | mismatch |
| d09ebfffcdd52ec094434c4609403d57 | 4 | 10 | mismatch |
| df61731f9a1063f89d7e122ddc837729 | 4 | (none) | task_mismatch(pred=left_right, gt=count) |
| 7be63640ba5492accf660bd9949ba096 | 2 | 3 | mismatch |
| 1525048bb97f6316de307427f17bd5a0 | 4 | 3 | mismatch |

### distance
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| 9629416750ea0cb3e80b92a76e75205a | 8.66 | 6.51 | distance_tol_fail(|Δ|=2.150) |
| b8ab4a53084e435692dae8d3a67431ae | 2.49 | 2.91 | distance_tol_fail(|Δ|=0.420) |
| f21729bbaf7ade6077de4db90ecde1a4 | 8.29 | 3.13 | distance_tol_fail(|Δ|=5.160) |
| 31a8d750cb241b8c1cba716152287fdb | 2.39 | 8.52 | distance_tol_fail(|Δ|=6.130) |
| 7f8594a87c9498f19088a716bb4baa11 | 9.45 | 2.68 | distance_tol_fail(|Δ|=6.770) |
| f0487ca9a06d1599674705212f7b2096 | 6.53 | (none) | task_mismatch(pred=left_right, gt=distance) |
| c73a331e6eccb709cb6373545efca5f3 | 7.96 | 4.42 | distance_tol_fail(|Δ|=3.540) |
| 87c8c952abf79d96eebd065db4546f77 | 3.99 | 5.3 | distance_tol_fail(|Δ|=1.310) |
| 77e158a0e6be6c5ed2db5bfeade38cdb | 11.0 | (none) | task_mismatch(pred=left_right, gt=distance) |
| 971de7a1d3dc112ba47e7572d1eba716 | 14.83 | 6.18 | distance_tol_fail(|Δ|=8.650) |
