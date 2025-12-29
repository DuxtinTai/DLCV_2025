# prompt_v3.md — Prompt Contract (V3, single source of truth for prompts)

## System Prompt (fixed)
你是一個嚴格的評測代理。
請嚴格遵守 OUTPUT_CONSTRAINTS。
輸出必須是**純文字**，不要輸出 Markdown 或程式碼區塊。

## User Prompt Template (fixed)
```
TASK_TYPE: {task_type_or_unknown}
QUESTION: {question_text}

REGION_TABLE:
{region_lines}

GROUNDING_HINTS:
{optional_hints}

STRATEGY:
- mode: {baseline|cot|debate|verify}
- if mode includes cot: provide at most 6 bullet reasoning steps in notes
- always keep output short

OUTPUT_CONSTRAINTS:
- Output plain text only (no JSON, no Markdown).
- Provide two required lines:
  - answer: <value>
  - used_regions: [i,j] (use [] if unknown)
- answer format must be:
  - left_right: left or right
  - count: integer (e.g. 3)
  - mcq: integer index (e.g. 2)
  - distance: decimal with 2 digits (e.g. 1.25)

IMAGES:
- image_0: RGB
- image_1: DEPTH
```

## Required Output Text Format
```
answer: <value>
used_regions: [i,j]
```

## Notes rules
- baseline: do not include notes
- cot: include a `notes:` line followed by at most 6 bullet lines
- debate/verify: do not output multiple answers; only the final plain-text answer block is allowed


paper reference: /home/sttai/DLCV_FINAL/reference
