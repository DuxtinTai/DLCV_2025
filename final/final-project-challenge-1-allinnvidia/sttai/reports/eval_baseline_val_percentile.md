# Evaluation Report

## Run Config
- prediction file: `output/baseline_val_percentile.jsonl`
- split: `val`
- distance tolerance: rel=0.10, abs=0.00
- strict_task_match: True
- coverage: 1.0000
- missing_pred_policy: predicted_only

## Accuracy
- overall_accuracy: 0.1683
- accuracy_on_predicted: 0.1683
- accuracy_with_missing_as_wrong: 0.1683

| Task | Accuracy | Correct/Total |
| --- | --- | --- |
| left_right | 0.4884 | 84/172 |
| mcq | 0.1007 | 15/149 |
| count | 0.0000 | 0/159 |
| distance | 0.0467 | 7/150 |

## Failures
### left_right
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| f20376002f9a9ce347d5caedd84a24fc | right | left | mismatch |
| d206fa35b3e6fb3820826dca5c208164 | right | left | mismatch |
| 79148d5b0c128fa770e7dc676381d176 | right | left | mismatch |
| 14c0d93714d02946ffb4b26d86e6c908 | right | left | mismatch |
| 74c630c14311c130651722d2796e2cb9 | right | left | mismatch |
| 6541e75b48a6aee083bd1590713496e1 | right | left | mismatch |
| 301654e2dab3de8ebdbf921522ae6a1e | right | left | mismatch |
| 3417e424e13e722dc0080b2971a103ea | right | left | mismatch |
| e24f7eac59182777eafbaf8a356844ca | right | left | mismatch |
| 86d86de77b9d6b230f6ad8e87ef2b299 | right | left | mismatch |

### mcq
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| 4c0ef335b516b7a7067041093590450c | 5 | 0 | mismatch |
| b6891eac3c3e851a41cf688e14c301c2 | 5 | 0 | mismatch |
| 3778998d20e90e32f03e0bbff49cb707 | 1 | 0 | mismatch |
| fe1ea9b2a9f2bfe4cb7bf7d7d60715a4 | 4 | 0 | mismatch |
| 972417cde039cb0a9821824a78487c4e | 12 | 0 | mismatch |
| 508707f3a5d2a9626b81b633fc51c1bd | 1 | 0 | mismatch |
| aacdec511507bee38df5d28cc72843a6 | 5 | 0 | mismatch |
| 5c2109524b332002ac61b4183c2b5ce7 | 3 | 0 | mismatch |
| eb3e0938d3d637b46c1ed9fa8795a625 | 5 | 0 | mismatch |
| cd5acc3fcfd01b901b12776127b84eb0 | 2 | 0 | mismatch |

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
| df61731f9a1063f89d7e122ddc837729 | 4 | 0 | mismatch |
| 0805e940ec5a887451a1b87bb1a39267 | 3 | 0 | mismatch |
| 7be63640ba5492accf660bd9949ba096 | 2 | 0 | mismatch |

### distance
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| 9629416750ea0cb3e80b92a76e75205a | 8.66 | 0.0 | distance_tol_fail(|Δ|=8.660) |
| fe8056e6929456b3d0e7676c0b642c6a | 13.65 | 0.0 | distance_tol_fail(|Δ|=13.650) |
| b8ab4a53084e435692dae8d3a67431ae | 2.49 | 0.0 | distance_tol_fail(|Δ|=2.490) |
| f21729bbaf7ade6077de4db90ecde1a4 | 8.29 | 0.0 | distance_tol_fail(|Δ|=8.290) |
| 31a8d750cb241b8c1cba716152287fdb | 2.39 | 0.0 | distance_tol_fail(|Δ|=2.390) |
| 7f8594a87c9498f19088a716bb4baa11 | 9.45 | 0.0 | distance_tol_fail(|Δ|=9.450) |
| f0487ca9a06d1599674705212f7b2096 | 6.53 | 0.0 | distance_tol_fail(|Δ|=6.530) |
| c73a331e6eccb709cb6373545efca5f3 | 7.96 | 0.0 | distance_tol_fail(|Δ|=7.960) |
| 87c8c952abf79d96eebd065db4546f77 | 3.99 | 0.0 | distance_tol_fail(|Δ|=3.990) |
| 77e158a0e6be6c5ed2db5bfeade38cdb | 11.0 | 0.0 | distance_tol_fail(|Δ|=11.000) |
