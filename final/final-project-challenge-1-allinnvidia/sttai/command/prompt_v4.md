# Prompt Contract v4 (Delimiter + Compact, Qwen2.5-VL)

This document is the **single source of truth** for prompt construction in this repo (v4).
All stage prompts **must** comply with the rules below.

## 0) Global hard rules

- **Plain text only**. No JSON. No Markdown. No code fences.
- **English only** for any string values (e.g., `ANSWER=left`, not Chinese text).
- Outputs must contain **EXACTLY the required lines** for that stage:
  - **No extra lines**
  - **No blank lines**
- Never output literal `<image>` / `<image_x>` tags.
- Two images are provided in order:
  - RGB first
  - DEPTH second
- Always include the final image marker line:
  - `IMAGES=RGB,DEPTH`

## 1) Stable delimiters (required)

Stage outputs are parsed using stable delimiters.

### Required keys
- `TASK_TYPE=<left_right|count|mcq|distance>`
- `ANSWER=<value>`
- `USED_REGIONS=[i,j,...]` (sorted ascending, or `[]`)

### Optional key
- `NOTES=<short>`
  - Allowed **only** when explicitly enabled (see Solve stage).
  - Must be **<= 120 characters**.
  - Must be **single line**.

### Formatting rules
- `USED_REGIONS` must be a JSON-style integer list, e.g. `[0,2]` or `[]`
- Do not add spaces around the `=`.
- Do not quote values (no `"left"`, use `left`).

## 2) Region table format (compact)

Each region line must use this compact schema (one line per region):

`R{i}: bbox=(x1,y1,x2,y2), c=(cx,cy), area=A, z=Z`

Notes:
- `z` is the depth median (or other agreed scalar depth feature).
- Extra statistics (e.g., `iqr=`) should be added **only** when:
  - task_type is `distance`, OR
  - an explicit flag enables it (e.g., `--include_iqr`)
- Avoid long prose in region lines.

## 3) System prompt (canonical)

Use this system prompt (or equivalent meaning) for all stages:

- You are a strict evaluation agent.
- Follow the user's constraints exactly.
- Output **plain text only**. No JSON, no Markdown, no code fences.
- Use English for any string values.
- Output **EXACTLY** the required lines for this stage, with **no extra lines** and **no blank lines**.
- `USED_REGIONS` must be a sorted ascending list like `[0,2]` or `[]`.
- Two images are provided in order: RGB then DEPTH.
- Never output any `<image>` tags.

## 4) Stage templates (User prompt bodies)

All stages include these common fields (unless noted):
- `TASK_TYPE: ...`
- `Q: ...`
- `REGIONS:` block
- `HINTS=...`
- `OUTPUT:` block describing the exact output lines required
- `IMAGES=RGB,DEPTH`

### 4.1 Routing (only if task_type is unknown in dataset)

**Purpose:** determine task type only.

**Output lines (exactly 1):**
- `TASK_TYPE=<left_right|count|mcq|distance>`

**Template:**
```
TASK_TYPE=unknown
Q={question}

REGIONS:
{region_lines}

HINTS=none

OUTPUT:
- Return exactly 1 line:
  TASK_TYPE=<left_right|count|mcq|distance>

IMAGES=RGB,DEPTH
```

### 4.2 Grounding (optional, keep minimal)

**Purpose:** choose relevant regions only.

**Output lines (exactly 1):**
- `USED_REGIONS=[i,j,...]` (or `[]`)

**Template:**
```
TASK_TYPE={task_type}
Q={question}

REGIONS:
{region_lines}

HINTS={hints_or_none}

OUTPUT:
- Return exactly 1 line:
  USED_REGIONS=[i,j,...]

IMAGES=RGB,DEPTH
```

### 4.3 Debate (optional)

#### Proposer
**Output lines (exactly 2):**
- `ANSWER=<value>`
- `USED_REGIONS=[...]`

#### Critic
**Output lines (exactly 1):**
- `ISSUES=<none|short sentence>`

#### Refiner
**Output lines (exactly 1):**
- `USED_REGIONS=[...]`

**Debate must not introduce evidence blocks or additional commentary lines.**

### 4.4 Solve (main answer stage)

**Output lines (exactly 2, plus optional NOTES):**
- Line 1: `ANSWER=<value>`
- Line 2: `USED_REGIONS=[...]`
- Optional Line 3: `NOTES=<short>`
  - Allowed **only** when CoT is enabled by config.
  - Must be <= 120 chars.

**Answer format constraints:**
- `left_right`: `left` or `right`
- `count`: integer (e.g., `3`)
- `mcq`: integer index (0-based, e.g., `2`)
- `distance`: decimal with exactly 2 digits (e.g., `1.25`)

**Template:**
```
TASK_TYPE={task_type}
Q={question}

REGIONS:
{region_lines}

HINTS={hints_or_none}
MODE={strategy_mode}
COT={0|1}

OUTPUT:
- Return exactly 2 lines:
  ANSWER=<value>
  USED_REGIONS=[i,j,...]
- If COT=1 only, you may add exactly 1 extra line:
  NOTES=<short, <=120 chars>

ANSWER_FORMAT:
- left_right: left|right
- count: integer
- mcq: integer index (0-based)
- distance: decimal with 2 digits

IMAGES=RGB,DEPTH
```

### 4.5 Verify (optional post-solve check)

**Purpose:** fix obvious formatting/range issues only.

**Output lines (exactly 2):**
- `ANSWER=<value>`
- `USED_REGIONS=[...]`

**Constraint:** do **not** add new reasoning; only fix formatting/range.

**Template:**
```
TASK_TYPE={task_type}
Q={question}

REGIONS:
{region_lines}

HINTS={hints_or_none}
PRIOR:
{solve_output}

OUTPUT:
- Only fix formatting/range issues.
- Return exactly 2 lines:
  ANSWER=<value>
  USED_REGIONS=[i,j,...]

ANSWER_FORMAT:
- left_right: left|right
- count: integer
- mcq: integer index (0-based)
- distance: decimal with 2 digits

IMAGES=RGB,DEPTH
```

### 4.6 Repair (fallback for malformed prior output)

Same as Verify, but with:
- `FAILED:` block instead of `PRIOR:`

## 5) Parsing expectations (for normalizer)

The parser/normalizer must:
- Prefer delimiter extraction (`ANSWER=`, `USED_REGIONS=`, `TASK_TYPE=`).
- If `USED_REGIONS` missing, fallback to `[]` and record parse status.
- For `distance`, enforce two decimals (format rounding if necessary).
- For `count`/`mcq`, enforce integer string.

## 6) Examples

### Solve (count)
```
ANSWER=3
USED_REGIONS=[0,2]
IMAGES=RGB,DEPTH
```

### Solve (distance)
```
ANSWER=1.25
USED_REGIONS=[1,4]
IMAGES=RGB,DEPTH
```

### Routing
```
TASK_TYPE=mcq
IMAGES=RGB,DEPTH
```
