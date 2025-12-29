# Depth Report

Split `val` → sampled 50 depth images (requested 50) from `val.json`.

## Global depth statistics
- dtypes: uint8: 50
- shapes: (1080, 1920): 50
- min/max: 0 / 255
- percentiles (p1/p50/p99): 5.00 / 131.00 / 248.00
- total pixels analyzed: 103,680,000

## Region depth probes (median & IQR)
| sample_id | region | area_px | median | iqr |
| --- | --- | ---: | ---: | ---: |
| `44ecca96` | 1 | 110719 | 102.00 | 42.00 |
| `0d112def` | 6 | 14169 | 139.00 | 7.00 |
| `2fd6aeb4` | 3 | 14645 | 163.00 | 4.00 |
| `2f6df37c` | 0 | 13447 | 130.00 | 11.00 |
| `6d7d0e89` | 10 | 26786 | 35.00 | 7.00 |
| `f61a04c7` | 8 | 7129 | 134.00 | 5.00 |
| `44ecca96` | 11 | 14121 | 129.00 | 9.00 |
| `73de5cc4` | 5 | 19013 | 88.00 | 9.00 |
| `f61a04c7` | 4 | 10432 | 128.00 | 6.00 |
| `655f6cc4` | 2 | 26071 | 172.00 | 13.00 |

## Scaling options
1. **Normalize to [0, 1]** by dividing by 255 — cheap, matches observed uint8 range.
2. **Calibrate using dataset percentiles**: keep uint8 but map p1→0 and p99→1 to suppress outliers before feeding depth to the model.

## Findings
**Finding**: Depth maps are stored as 1080×1920 uint8 images with values concentrated between roughly p1=0 and p99≈255, so scaling can stay linear.
**Evidence**:
- `44ecca960ac5ae26bb3fd031c32950cb` region 1 → median 102.00, IQR 42.00
- `0d112def5f9006b3807d527313c5bbc3` region 6 → median 139.00, IQR 7.00
- `2fd6aeb4e1a3f3ec89635dbbe64d710d` region 3 → median 163.00, IQR 4.00
**Impact**: Pre-processing can load depth alongside RGB without costly normalization; region table can include raw medians as-is.
**Decision needed**: choose between (1) global [0,1] scaling or (2) percentile-based normalization for robustness.
