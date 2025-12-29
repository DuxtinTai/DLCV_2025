# Qwen2.5-VL Training-free 專題實作流程圖（共編版）

> 目標：先把 **可切換策略** 的完整 pipeline 建好（四題型都能出 normalized_answer），並且一開始就能做 evaluation / ablation。
>
> 核心原則：**結構化輸入 + 嚴格正規化 + 受控上下文**；推理策略（CoT / Debate / Woodpecker-style Verify）用 config 開關控制。

---

## 0. 全局設定（Run Config）

### 0.1 Strategy 組合與執行順序（Hard Rules, v3）

**合法 strategy 組合（config-level）：**
- `baseline`
- `baseline + verify`
- `cot`
- `cot + verify`
- `debate`
- `debate + cot`
- `debate + cot + verify`

**固定執行順序（不可更動）：**
```
Routing → Grounding → (Debate) → Solve → (CoT) → (Verify) → Normalize
```

**禁止事項：**
- 不允許 `verify` 在 `solve` 之前執行
- 不允許 `cot` 作用在 `verify` 階段
- 不允許多次 verify retry（最多 1 次）


- `model`: Qwen2.5-VL-7B-Instruct
- `mode`: `baseline|cot|debate|verify`（可組合；用 config 控制）
- `use_depth`: true（RGB + Depth 一起餵）
- `use_rle_features`: true（只做數值/文字特徵，不存圖）
- `max_new_tokens`: 128（先保守）
- `image_long_side`: 672（先保守）
- `log_format`: jsonl（每題一行）

---

## 1. Pipeline 概覽（Flow）

> 改動重點：不再堅持單一策略，而是把「策略」做成可插拔模組：
> - **Baseline**：單輪 solve + normalize
> - **CoT**：在 solve 階段啟用結構化推理（短 CoT）
> - **Debate**：在 grounding 或決策前做 1–2 輪互評（短上下文）
> - **Verify (Woodpecker-style)**：在 solve 後做一次短驗證/修正
>
> 原則：**每一階段只傳遞必要摘要欄位**，避免上下文膨脹。

```mermaid
flowchart TD
  A[Load sample: JSON entry] --> B[Read RGB + Depth (on-the-fly)]
  B --> C[Decode RLE masks (on-the-fly)]
  C --> D[Compute structured region features]

  D --> R{Task Routing
(from dataset or model)}
  R --> G0[Grounding
(select target/ref/candidates)]

  G0 --> DB{Debate?
(0-2 rounds, short)}
  DB -->|off| S0
  DB -->|on| G1[Grounding Refine
(keep only summary)]
  G1 --> S0[Solve
(Qwen inference)]

  S0 --> COT{CoT?
(short, structured)}
  COT -->|off| V0
  COT -->|on| S1[Solve w/ CoT
(structured reasoning)]
  S1 --> V0{Verify?
(Woodpecker-style, short)}
  V0 -->|off| N0
  V0 -->|on| V1[Verify & Repair
(1 retry max)]
  V1 --> N0[Normalize
(strict extractor)]

  N0 --> H[Write prediction + logs]
  H --> I[Evaluation + metrics]
```


---

## 2. Dataset I/O（預設不落盤；允許少量抽樣保存 debug artifacts）

### 2.1 單筆輸入
- `sample_id`
- `question_text`
- `task_type`（若資料有就用；沒有就讓模型輸出，但先假設資料有）
- `rgb_path`, `depth_path`
- `regions`: RLE list (N regions)

### 2.2 即時預處理（每次處理一次、不要存圖）

對每個 region（mask）計算：
- `bbox`: (xmin, ymin, xmax, ymax)
- `centroid_2d`: (cx, cy)
- `area_px`
- `depth_median`（mask 內 depth 的 median）
- `depth_iqr`（可選，用於偵測雜訊）

輸出成一個「Region Table」（純文字/數值）：
- `Region i: bbox=..., centroid=..., area=..., z_med=...`

### 2.3 Debug samples（允許少量保存，用於你檢查合理性）

> 目的：讓你可以看到 **中間產物是否合理**（region 特徵、prompt、模型輸出、normalizer），但不會對整個 dataset 產生大量檔案。

#### 2.3.1 開關與上限
- `--debug_dir samples/`（預設關閉）
- `--debug_save_k 10`：最多保存 K 筆
- `--debug_save_on_fail true`：normalize / eval 失敗即保存
- `--debug_save_images false`：是否輸出疊圖（預設 false）

#### 2.3.2 每筆保存內容（建議）
保存到 `samples/{sample_id}/`：
- `meta.json`
- `region_table.txt`
- `prompt.txt`
- `raw_output.txt`
- `normalized.json`
- （可選）`overlay_rgb.png`
- （可選）`overlay_depth.png`

> **硬性要求**：
> - 禁止 dataset-wide caching（禁止每筆都存）
> - debug artifacts 必須可由參數完全關閉

---

## 3. 策略化 Prompt：Structured Prompt（四題型共用，支援策略切換）

> 改動重點：把「Routing / Grounding / Solve / Verify / Normalize」的 I/O 都收斂成固定欄位，避免多輪對話造成 prompt 膨脹。

### 3.1 Prompt 結構

**System**：要求嚴格輸出 JSON，且只輸出最終 JSON。

**User**：包含以下區塊（順序固定）
1) `TASK_TYPE`（若已知就給；未知則填 `unknown`）
2) `QUESTION`
3) `REGION_TABLE`（N 行；純文字/數值）
4) `GROUNDING_HINTS`（可空；例如已知 mask/候選集合時提供）
5) `INSTRUCTIONS`（輸出格式、限制）
6) `<images>`：RGB + Depth

### 3.2 統一輸出格式（模型必須遵守）

> 這個輸出同時支援：
> - dataset 已提供 task_type：模型照抄
> - dataset 未提供 task_type：模型自行判斷
> - Grounding/Verify：用 `used_regions` 和 `checks` 留下可追溯證據

```json
{
  "task_type": "left_right|distance|count|mcq",
  "normalized_answer": "...",
  "confidence": 0.0,
  "used_regions": [0, 1],
  "checks": [
    {"name": "format", "pass": true},
    {"name": "range", "pass": true}
  ],
  "notes": "optional short"
}
```

> `normalized_answer` 規則：
> - left_right: `left` / `right`
> - count: `"<int>"`
> - mcq: `"<int_index>"`
> - distance: `"<float>"`（建議 2 位小數）

---

## 3.5 五階段細節（支援策略切換）

### 3.5.1 Task Routing
- **優先**：若 JSON 已有 `category`/`task_type`，直接用
- **備援**：若沒有，讓模型輸出 `task_type`（短輸出）

### 3.5.2 Grounding

**`used_regions` 責任歸屬（Hard Rule）：**
- 最終寫入輸出 JSON 的 `used_regions`，必須來自「最後一個啟用的策略階段」，優先順序為：
```
Debate refine > Solve > Verify
```
- 早期階段產生的 `used_regions` 僅供內部使用，不可直接輸出。

- Baseline：在 solve 同輪讓模型回報 `used_regions`
- Debate（可選）：先讓 Proposer 選 regions + draft，再讓 Critic 指出可能的 region 錯誤；最後 Refiner 只輸出 **精簡摘要**（`used_regions` + 1–3 條證據）
- Baseline：在 solve 同輪讓模型回報 `used_regions`
- Debate（可選）：先讓 Proposer 選 regions + draft，再讓 Critic 指出可能的 region 錯誤；最後 Refiner 只輸出 **精簡摘要**（`used_regions` + 1–3 條證據）

### 3.5.3 Solve
- Baseline：單次生成答案 + `used_regions`
- CoT（可選）：只允許 **短、結構化** reasoning（例如 3–6 行條列），避免 token 膨脹

### 3.5.4 Verify & Repair（Woodpecker-style，可選、短）
- 只做「關鍵錯誤」驗證：格式/範圍/一致性
- 若 fail：最多 1 次 retry（同樣短輸出，且不回填完整歷史）

### 3.5.5 Normalize
- 永遠執行：外部 Normalizer 抽取 `normalized_answer`

---

## 4. Normalizer（必做，避免 0 分）

### 4.1 輸入
- model raw output text
- task_type

### 4.2 規則（先保守）
- 若輸出非 JSON：嘗試從文字中抽取最可能答案（regex）
- 若 JSON：只取 `normalized_answer`
- 驗證格式：
  - left_right 是否為 {left,right}
  - count/mcq 是否為整數
  - distance 是否為可解析浮點

---

## 5. Logging（為後續 ablation 留鉤子）

每題寫一行 jsonl：
- `sample_id`, `task_type`, `question`
- `model_name`, `mode`, `max_new_tokens`, `image_long_side`
- `region_table_hash`（可選，便於重現）
- `raw_output`
- `normalized_answer`
- `gt_answer`（train/val 才有）
- `is_correct` / `error`（若 eval 可得）

---

## 6. Evaluation（先做最簡版）

- left_right / mcq：Accuracy
- count：Exact match accuracy
- distance：Acc@10（±10%）

---

## 7. 接下來我們要一起補的地方（TODO）

> 你說得對：這些 TODO 很適合先讓 Codex 做「觀察 + 回報」，我們再根據回報把規格定稿並推進實作。

### 7.1 Observation Tasks（給 Codex 先做）

#### T1. Dataset JSON schema 探勘
- 目標：確認 `task_type/category`、RLE 存放 key、GT answer key、圖片檔名規則。
- Codex 要做：
  - 列出 train/val/test JSON 的 top-level keys
  - 抽 5 筆樣本（涵蓋四題型）列出：
    - `image` / RGB path / Depth path 的來源規則
    - question text 的欄位路徑（例如 `conversations[0].value`）
    - GT answer 的欄位路徑（若 train/val 有）
    - RLE 的欄位路徑（每個 region 是否有 id）
- 交付：`schema_report.md`（附 5 筆精簡片段）

#### T2. Depth 圖數值語意探勘
- 目標：確認 depth 值型態與量綱（是否已是 meters、是否需要 scaling/normalize）。
- Codex 要做：
  - 隨機抽 50 張 depth 圖：輸出 dtype、min/max、percentiles（p1/p50/p99）
  - 檢查是否存在固定縮放（例如 0..65535）或離散化
  - 用 mask 區域取樣：比較不同物體 `z_med` 的相對排序是否合理
- 交付：`depth_report.md` + 可重跑腳本 `analyze_depth.py`

#### T3. Region 數量 N 分佈探勘（決定是否要壓縮/Top-K）
- 目標：估算 REGION_TABLE 長度是否會爆 context。
- Codex 要做：
  - 統計 N 分佈（min/mean/p50/p90/p99/max）
  - 粗估 REGION_TABLE token 成本（每行固定欄位）
  - 若 p90 以上過大：提出「不改模型」的壓縮方案（例如欄位裁剪、候選子集）
- 交付：`regions_report.md` + `analyze_regions.py`

#### T4. Question / `<mask>` 模板探勘
- 目標：確認 `<mask>` 用法與四題型問句結構（尤其 mcq 的選項格式）。
- Codex 要做：
  - 每題型抽 50 條：
    - `<mask>` 出現次數分佈
    - 是否指向「第 k 個 mask」或「遮罩區域」
    - mcq 的選項表達方式（A/B/C/D、index、或自然語言）
- 交付：`question_report.md`

---

### 7.2 Codex 回報格式（固定模板）

- **Finding**：一句話總結
- **Evidence**：3–5 個具體例子（sample_id + 關鍵欄位片段）
- **Impact**：對 pipeline 哪一段有影響（Prompt / Normalizer / Region Table / Eval）
- **Decision needed**：需要我們決策的 1–2 個選項（附 pros/cons）

---

### 7.3 我們要等回報後定稿的決策點

1) `task_type` 來源：dataset 可信度 vs 模型備援
2) depth scaling：是否需要 `depth = depth / scale` 或 normalize
3) REGION_TABLE 壓縮規格：保留欄位、是否啟用 Top-K
4) mcq / distance 的 `normalized_answer` 格式（index 起始、距離小數位）
5) Prompt 定稿（system/user）與 token 上限

---

## 8. 我們接下來的討論順序（建議）

1) T1 schema（先把資料 I/O 定死）
2) T4 question/mask（定 Prompt）
3) T2 depth（定預處理）
4) T3 regions 分佈（定是否壓縮）
5) 依以上結果，最後定 Normalizer 規則

> 若你同意這個順序，以下我已經補上：
> - **A) 可直接貼給 Codex 的任務指令**（含檔名、輸出路徑、執行方式）
> - **B) `## 3.3 Prompt Template (final)` 與 `## 4.3 Normalizer Regex Spec` 的占位版**（可直接實作；細節等回報再收斂）

---

## 9. A) 給 Codex 的任務指令（可直接貼上）

> 你在本 repo/作業目錄下新建 `tools/` 與 `reports/`。所有腳本放 `tools/`，所有報告輸出放 `reports/`。
>
> **硬性要求**：
> - 不要把 preprocessing 圖片存盤（no caching images）。
> - 所有分析腳本都要可重跑：`python tools/<script>.py --root <DATA_ROOT> --split <train|val|test> --out reports/<name>.md`。
> - 報告請用 Markdown，並附少量樣本片段（禁止把整份 JSON dump 出來）。

### (Codex Task Pack)

#### Task T1 — Dataset JSON schema 探勘
1) 寫 `tools/analyze_schema.py`
2) 讀取 `<DATA_ROOT>/<split>.json`（或實際檔名，請自行探勘）
3) 輸出 `reports/schema_report.md`

`schema_report.md` 需包含：
- train/val/test 各自的 top-level keys（列表）
- 5 筆樣本（涵蓋四題型，若找不到就說明原因）
  - sample_id / image_id
  - RGB/Depth path 規則（實際路徑拼法）
  - question text 欄位路徑（例：`conversations[0].value`）
  - GT answer 欄位路徑（若存在）
  - RLE 欄位路徑 + region id 是否存在

執行方式（示例）：
- `python tools/analyze_schema.py --root <DATA_ROOT> --out reports/schema_report.md`

#### Task T2 — Depth 圖數值語意探勘
1) 寫 `tools/analyze_depth.py`
2) 隨機抽 50 張 depth 圖（可用固定 seed）
3) 輸出 `reports/depth_report.md`

`depth_report.md` 需包含：
- depth dtype、shape
- min/max、p1/p50/p99（整體）
- 若有 mask：抽樣 10 個 region，計算 mask 內 depth 的 median/IQR
- 對「是否需要 scaling」給出 2 個合理選項（附 evidence）

執行方式（示例）：
- `python tools/analyze_depth.py --root <DATA_ROOT> --split train --num 50 --seed 0 --out reports/depth_report.md`

#### Task T3 — Region 數量 N 分佈探勘
1) 寫 `tools/analyze_regions.py`
2) 統計每張圖 region 數 N 分佈
3) 輸出 `reports/regions_report.md`

`regions_report.md` 需包含：
- N 的 min/mean/p50/p90/p99/max
- REGION_TABLE 的粗略 token 成本估算（以固定欄位格式推算）
- 若 p90 太大：提出 1 個「欄位裁剪」與 1 個「候選子集」方案（pros/cons）

執行方式（示例）：
- `python tools/analyze_regions.py --root <DATA_ROOT> --split train --out reports/regions_report.md`

#### Task T4 — Question / <mask> 模板探勘
1) 寫 `tools/analyze_questions.py`
2) 每題型抽 50 條（若不足則如實回報）
3) 輸出 `reports/question_report.md`

`question_report.md` 需包含：
- `<mask>` 出現次數分佈（每題型）
- mcq 的選項表達（A/B/C/D、數字 index、或自然語言）
- 3–5 條典型 question 範例（精簡）

執行方式（示例）：
- `python tools/analyze_questions.py --root <DATA_ROOT> --split train --k 50 --seed 0 --out reports/question_report.md`

### 回報模板（每份 report 的結尾都要附上）
- **Finding**：一句話總結
- **Evidence**：3–5 個具體例子（sample_id + 關鍵欄位片段）
- **Impact**：對 pipeline 哪一段有影響（Prompt / Normalizer / Region Table / Eval）
- **Decision needed**：需要我們決策的 1–2 個選項（附 pros/cons）

---

## 10. B) Prompt 與 Normalizer（Hard Contract, v3）

**Prompt 單一來源規則（Hard Rule）：**
- `prompt.md` 是 **唯一可實作的 Prompt Contract**
- 本節僅說明設計意圖與摘要結構，不得作為實作依據


## 3.3 Prompt Template (final)（占位版，可直接上線 baseline）

> 目標：短上下文 + 強制 JSON + 可插拔策略。
>
> **重要**：Debate / Verify 若啟用，請不要把完整歷史回填；只回填 `summary` 欄位（見下）。

### 3.3.1 System Prompt（固定）

- 你是一個嚴格的評測代理。
- 你必須輸出 **單一 JSON**，不要輸出任何額外文字。
- `normalized_answer` 必須符合指定格式（依 task_type）。
- `used_regions` 必須是整數列表（可以空，但建議填）。

### 3.3.2 User Prompt（固定框架，內容填充）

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
- Output a single JSON object only.
- normalized_answer must be one of:
  - left_right: "left" or "right"
  - count: integer as string, e.g. "3"
  - mcq: integer index as string, e.g. "2"
  - distance: float as string with 2 decimals, e.g. "1.25"

IMAGES:
- image_0: RGB
- image_1: DEPTH
```

### 3.3.3 Debate/Verify 的摘要回填格式（占位）

> Codex 實作時請定義 `summary` 結構，後續每輪只傳這個，不傳全文。

```json
{
  "summary": {
    "task_type": "...",
    "draft_answer": "...",
    "used_regions": [0, 1],
    "evidence": ["...", "..."]
  }
}
```

---

## 4.3 Normalizer Regex Spec（占位版，先保守可用）

> 目標：永遠產出合法的 `normalized_answer`，避免 0 分。

### 4.3.1 輸入/輸出
- Input: `raw_output: str`, `task_type: str`
- Output: `(normalized_answer: str, parse_status: str, extracted_from: str)`
  - `parse_status ∈ {json_ok, json_bad, regex_ok, regex_fail}`
  - `extracted_from ∈ {json_field, regex, fallback}`

### 4.3.2 解析順序
1) 嘗試 parse JSON（允許前後有雜訊：先抓第一個 `{...}` 區塊再 parse）
2) 若 JSON 成功：取 `normalized_answer`
3) 若 JSON 失敗：進入 regex fallback
4) regex 仍失敗：回傳最保守 fallback（依題型）並標記 `regex_fail`

### 4.3.3 Regex 規則（建議）
- left_right:
  - 優先匹配 `\b(left|right)\b`（不分大小寫）
- count/mcq:
  - 匹配第一個整數：`(-?\d+)`，再做範圍檢查（負數→fallback）
- distance:
  - 匹配第一個浮點/整數：`(-?\d+(?:\.\d+)?)`，負數→fallback；輸出格式化到 2 位小數

### 4.3.4 Fallback（最保守）
- left_right: "left"
- count: "0"
- mcq: "0"（或 "1"，待 T4 回報確認 index 起始）
- distance: "0.00"

### 4.3.5 單元測試占位（請 Codex 一起做）
- 寫 `tests/test_normalizer.py`（或同等簡單測試檔）
- 覆蓋：純 JSON、JSON 外有雜訊、純文字、混合輸出、空輸出
