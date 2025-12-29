# codex_context_v3.md — Design Intent (WHY, V3)

This project builds a **training-free** multimodal reasoning pipeline using **Qwen2.5-VL-7B-Instruct**.

## Non‑negotiable constraints
1) Training‑free only: no finetuning, no retraining, no learned auxiliary modules.
2) Strict normalization: always produce a valid `normalized_answer`; malformed output is treated as zero.
3) Controlled context: Debate/Verify must pass only short **summaries**, never full transcripts.
4) Debuggable: allow **limited** debug artifacts, but **never** do dataset-wide caching.

## Strategy semantics (must follow spec)
- baseline: single-pass solve + normalize.
- cot: short, structured reasoning; do not expand context.
- debate: 0–2 short rounds; used to refine grounding/region selection.
- verify (Woodpecker-style): short check + at most 1 repair retry.

## Priority order (conflicts)
codex_spec_v3.md > codex_tasks_v3.md > prompt_v3.md
