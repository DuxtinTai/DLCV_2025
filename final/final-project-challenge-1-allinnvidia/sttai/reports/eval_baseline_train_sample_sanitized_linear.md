# Evaluation Report

## Run Config
- prediction file: `output/baseline_train_sample_sanitized_linear.jsonl`
- split: `train_sample_sanitized`
- distance tolerance: rel=0.10, abs=0.00
- strict_task_match: True
- coverage: 1.0000
- missing_pred_policy: predicted_only

## Accuracy
- overall_accuracy: 0.1800
- accuracy_on_predicted: 0.1800
- accuracy_with_missing_as_wrong: 0.1800

| Task | Accuracy | Correct/Total |
| --- | --- | --- |
| left_right | 0.5625 | 9/16 |
| mcq | 0.3214 | 9/28 |
| count | 0.0000 | 0/17 |
| distance | 0.0000 | 0/39 |

## Failures
### left_right
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| 8babdbf2f64837c9ea31c14aaeb18e04 | right | left | mismatch |
| b09090c5d237e9be0cde17489c9ba17f | right | left | mismatch |
| 0877d5045a17b520725ae352895f7205 | right | left | mismatch |
| 27bb626c77362468e68281198bd64dbb | right | left | mismatch |
| 131cecdf2fbdda2cdd93b47e82d97b59 | right | left | mismatch |
| 6bb9654c906e82cf22e5c0d0dcd8d642 | right | left | mismatch |
| 363af552bae1cb87d240c0fc7d13d680 | right | left | mismatch |

### mcq
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| e6f08787cba0eb0e6f5386a81016cb94 | 5 | 0 | mismatch |
| 959f972edfa7973adcdecbb1db01c20a | 1 | 0 | mismatch |
| dbeeba4be44c295d9b1173cf5beda0fc | 2 | 0 | mismatch |
| 92b912f6220c4470d54487b5589aa7a2 | 1 | 0 | mismatch |
| a48d4813c4877c5887d389f26fa210ad | 2 | 0 | mismatch |
| 75fc95accee51fc2da46b3aa7e341ea0 | 2 | 0 | mismatch |
| e7d088942d26140faa615e0d5883fe2b | 1 | 0 | mismatch |
| bd0011d1696b5658fe203b159c709d53 | 2 | 0 | mismatch |
| 50decea4ed30a4fac4b8505cc1d9fd6b | 3 | 0 | mismatch |
| 8af7906906125ad855ff9c4a1c9bef22 | 3 | 0 | mismatch |

### count
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| dcf05ff2060ed39e62dc0aecee685f86 | 2 | 0 | mismatch |
| 62be728ea6e81f83e23111f63b45b937 | 4 | 0 | mismatch |
| f4e1f00934129ec486d46b1ec9659894 | 3 | 0 | mismatch |
| 2ef87a8c3d592adfc14703fc1d5d1710 | 2 | 0 | mismatch |
| 62b78b70fe2f38cde5f19ec6cc7aa1a1 | 3 | 0 | mismatch |
| 1c533227efb0457f34415f29c252e1fe | 1 | 0 | mismatch |
| b64bfb78ad835297c595c4d7c4078e9a | 3 | 0 | mismatch |
| a0f8d52c7ebe47cfe3dcd97cd7dba598 | 3 | 0 | mismatch |
| 3079dfef9b59a61357271556eaea82a4 | 3 | 0 | mismatch |
| 997f18005ac347be8102a7cade73b42b | 3 | 0 | mismatch |

### distance
| sample_id | gt | pred | reason |
| --- | --- | --- | --- |
| 6f2d9687947435a3b9797ad265a790f9 | 9.81 | 0.0 | distance_tol_fail(|Δ|=9.810) |
| d2d0eafc9ed37ee18f29b9867cc16e15 | 1.64 | 0.0 | distance_tol_fail(|Δ|=1.640) |
| fd6e898c19a977b0c7fe89175bd4f991 | 6.83 | 0.0 | distance_tol_fail(|Δ|=6.830) |
| 84a3a897062d5a836de0a48982ccfbc9 | 6.83 | 0.0 | distance_tol_fail(|Δ|=6.830) |
| 00486c5db874526c21e5274f89e245ea | 3.07 | 0.0 | distance_tol_fail(|Δ|=3.070) |
| 636a4d41c75a5d7331fe659dbbe4a485 | 5.02 | 0.0 | distance_tol_fail(|Δ|=5.020) |
| d5d4e63987b3b3bc8abc35c6c0961fc2 | 2.83 | 0.0 | distance_tol_fail(|Δ|=2.830) |
| e2f21ebe6a32fcb68a5ef6f7ff26f519 | 4.22 | 0.0 | distance_tol_fail(|Δ|=4.220) |
| 2cf163f1112975428ce6f731549fecb8 | 5.13 | 0.0 | distance_tol_fail(|Δ|=5.130) |
| 62a776a7a0e31c9332149aba98a02e08 | 7.08 | 0.0 | distance_tol_fail(|Δ|=7.080) |
