# Regions Report

Split `val` (`val.json`) → 650 samples analyzed.

## Region count statistics
- min/mean/p50/p90/p99/max = 2 / 7.04 / 7 / 13 / 15 / 15
- token cost estimate (per-region 20 tokens): p50≈140, p90≈260, p99≈300, max≈300

## Compression options (p90 guardrail)
- Current p90 is manageable; no trimming required, but be ready to drop derived stats if new data inflates counts.

## Findings
**Finding**: Region counts stay within a tight band (median 7, p90 13) so the REGION_TABLE fits into the prompt budget with ~20 tokens per region.
**Evidence**:
- `aff5479b81c95b0194f58dbaaa041332` → 2 regions
- `90a874c689c07c9d4c368290a2d0ca13` → 7 regions
- `43fe6f0299311fa929720feeb089723f` → 15 regions
**Impact**: Unless the full train split contains heavier scenes, we can ship the baseline Region Table without aggressive pruning.
**Decision needed**: confirm acceptable token budget per region (current estimate uses 20) and whether to implement the trimming fallback.
