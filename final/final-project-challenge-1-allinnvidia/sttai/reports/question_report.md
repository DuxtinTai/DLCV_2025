# Question Report

## left_right
- total samples: 177
- `<mask>` distribution: 2×`<mask>`:177
- sample questions:
  - `1c7d2b45997fdcf56875c41c78cc8a5d` (2 masks): From this viewpoint, does the pallet <mask> appear on the left-hand side of the pallet <mask>?
  - `f20376002f9a9ce347d5caedd84a24fc` (2 masks): Looking from this perspective, is the pallet <mask> to the left of the pallet <mask>?
  - `683024c1aaab4619228cbf6aad7e2c69` (2 masks): Is the pallet <mask> to the left of the pallet <mask> from the image's perspective?
  - `2203975435d2af8870ac484ce79f8cd9` (2 masks): Is the pallet <mask> positioned on the right side of the pallet <mask> relative to the observer?
  - `b8cf7b69934fdeb191e92d0a9030f70c` (2 masks): Is the buffer region <mask> to the left of the buffer region <mask> from the image's perspective?

## distance
- total samples: 154
- `<mask>` distribution: 7×`<mask>`:35, 2×`<mask>`:29, 12×`<mask>`:23, 4×`<mask>`:19, 9×`<mask>`:12, 8×`<mask>`:10, 13×`<mask>`:8, 10×`<mask>`:6, 6×`<mask>`:5, 5×`<mask>`:5, 11×`<mask>`:2
- sample questions:
  - `9629416750ea0cb3e80b92a76e75205a` (2 masks): Give me the distance from the pallet <mask> to the pallet <mask>.
  - `c0e0d3e2710a022a63b5144b93fd1edb` (7 masks): Given the pallets <mask> <mask> <mask> <mask> <mask> <mask>, give me the distance from the leftmost pallet to the shelf <mask>.
  - `d82797fc8526e011d75156ddd91d1bed` (2 masks): Could you measure the distance between the pallet <mask> and the pallet <mask>?
  - `15772ff75c3e9c355be7a5f0f8365e56` (12 masks): How close is the leftmost pallet to the shelf on the right among the pallets <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask> and shelves <mask> <mask>?
  - `3180e1573ae22f0f7659fb3f0db67f7c` (4 masks): Among the buffer zones <mask> <mask> <mask>, how far is transporter <mask> from the rightmost buffer zone?

## count
- total samples: 166
- `<mask>` distribution: 13×`<mask>`:49, 9×`<mask>`:36, 11×`<mask>`:19, 8×`<mask>`:18, 10×`<mask>`:18, 15×`<mask>`:12, 12×`<mask>`:11, 7×`<mask>`:3
- sample questions:
  - `5c0cb4e4cdb96244c79487c8f0a959b5` (9 masks): How many pallets are present in the leftmost buffer region, given the buffer masks <mask> <mask> <mask> and pallet masks <mask> <mask> <mask> <mask> <mask> <mask>?
  - `b0b40b5538ae5fe2d133d4004f1809c6` (13 masks): Based on the provided buffer masks <mask> <mask> <mask> and pallet masks <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask>, what is the count of pallets in t...
  - `664dce6f776054867e5277f9daab413b` (12 masks): What is the count of pallets in the right buffer region according to the buffer masks <mask> <mask> <mask> and pallet masks <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mas...
  - `1e022efe63a23138b3b240e2d5242cc6` (10 masks): Given the buffer regions <mask> <mask> <mask> and the pallets <mask> <mask> <mask> <mask> <mask> <mask>, how many pallets are there in the buffer region closest to the shelf <ma...
  - `51493fab85f628e48c74a2a7aaf80ab7` (13 masks): Given the buffer masks <mask> <mask> <mask> and pallet masks <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask>, how many pallets can be found in the middle b...

## mcq
- total samples: 153
- `<mask>` distribution: 11×`<mask>`:43, 13×`<mask>`:25, 3×`<mask>`:20, 8×`<mask>`:15, 9×`<mask>`:12, 4×`<mask>`:11, 6×`<mask>`:11, 7×`<mask>`:7, 5×`<mask>`:5, 10×`<mask>`:4
- option formats: mask_index:153
- sample questions:
  - `378cde1909699a31141be75757281240` (11 masks): From the available pallets in <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask>, which one should the transporter at <mask> pick up first?
  - `91adb9edc36fc8c952c2b9238c92a063` (11 masks): Given the available transporters <mask> <mask> <mask> and pallets <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask>, which pallet is the best choice for automated pickup b...
  - `3778998d20e90e32f03e0bbff49cb707` (4 masks): Among the buffer regions <mask> <mask> <mask>, which one is the nearest to the shelf <mask>?
  - `0d7c61cf9f21d038d951f613a16145ea` (4 masks): In the given buffer zones <mask> <mask> <mask>, which one is the nearest to <mask>?
  - `972417cde039cb0a9821824a78487c4e` (13 masks): Considering the transporters <mask> <mask> <mask> and the pallets <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask> <mask>, which pallet is the optimal choice for a...

## Findings
**Finding**: All task types rely heavily on `<mask>` references (median 2–9 per question); MCQ prompts never expose textual choices, instead pointing to mask indices.
**Evidence**:
- `left_right` example `1c7d2b45997fdcf56875c41c78cc8a5d` uses 2 `<mask>` tokens
- `distance` example `9629416750ea0cb3e80b92a76e75205a` uses 2 `<mask>` tokens
- `count` example `5c0cb4e4cdb96244c79487c8f0a959b5` uses 9 `<mask>` tokens
- `mcq` example `378cde1909699a31141be75757281240` uses 11 `<mask>` tokens
**Impact**: Prompt template must surface `<mask>` ordering clearly and ensure MCQ normalization maps mask order to integer indices.
**Decision needed**: confirm whether MCQ answers should align with 1-indexed mask ordering or dataset-specific numbering.
