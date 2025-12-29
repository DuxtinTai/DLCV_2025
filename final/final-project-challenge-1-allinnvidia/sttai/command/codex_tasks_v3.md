# codex_tasks_v3.md — Phase-0 Observation Tasks (V3)

Goal: run dataset reconnaissance to remove ambiguity before implementing full inference.

## Hard constraints
- Do NOT cache preprocessed images for the full dataset.
- Do NOT dump entire JSON files into reports.
- Reports must be Markdown.
- Every report MUST end with:
  - Finding
  - Evidence
  - Impact
  - Decision needed

## Repo layout
Create:
- tools/
- reports/
- samples/ (only if debug is enabled; default OFF)

## Tasks to implement (T1–T4)

### T1 — Dataset JSON schema exploration
Script: tools/analyze_schema.py
Output: reports/schema_report.md

Must include:
- top-level keys for train/val/test
- 5 samples (cover 4 task types if possible)
  - sample_id/image_id
  - RGB path rule
  - Depth path rule
  - question field path
  - GT answer field path (if exists)
  - RLE field path and whether region ids exist

CLI pattern (example):
python tools/analyze_schema.py --root <DATA_ROOT> --out reports/schema_report.md

### T2 — Depth semantics exploration
Script: tools/analyze_depth.py
Output: reports/depth_report.md

Must include:
- sample 50 depth images (fixed seed)
  - dtype, shape
  - min/max, p1/p50/p99
- sample 10 random regions
  - depth median and IQR inside mask
- propose 2 scaling options with evidence

CLI pattern (example):
python tools/analyze_depth.py --root <DATA_ROOT> --split train --num 50 --seed 0 --out reports/depth_report.md

### T3 — Region count distribution
Script: tools/analyze_regions.py
Output: reports/regions_report.md

Must include:
- region count stats: min/mean/p50/p90/p99/max
- estimate REGION_TABLE token cost
- if p90 is large:
  - propose 1 field-trimming option (pros/cons)
  - propose 1 candidate-subset option (pros/cons)

CLI pattern (example):
python tools/analyze_regions.py --root <DATA_ROOT> --split train --out reports/regions_report.md

### T4 — Question / <mask> template analysis
Script: tools/analyze_questions.py
Output: reports/question_report.md

Must include:
- per task type sample 50 questions (or report if insufficient)
- <mask> count distribution
- MCQ option formats (A/B/C/D vs numeric index vs natural language)
- 3–5 representative question examples

CLI pattern (example):
python tools/analyze_questions.py --root <DATA_ROOT> --split train --k 50 --seed 0 --out reports/question_report.md

## Debug samples (optional, must be configurable)
If enabled, save at most K samples to samples/{sample_id}/ with:
- meta.json
- region_table.txt
- prompt.txt
- raw_output.txt
- normalized.json
Optional overlays only if enabled and keep very limited.

Required flags:
- --debug_dir samples/
- --debug_save_k 10
- --debug_save_on_fail true
- --debug_save_images false
