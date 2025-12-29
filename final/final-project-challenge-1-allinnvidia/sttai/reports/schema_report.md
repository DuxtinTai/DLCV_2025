# Schema Report

## Top-level keys per split
- `train` (train.json, 23138 samples parsed): keys = `category`, `conversations`, `freeform_answer`, `id`, `image`, `normalized_answer`, `rle`
  - parse warning: JSONDecodeError: Expecting ',' delimiter: line 27 column 361 (char 1790)
- `val` (val.json, 650 samples parsed): keys = `category`, `conversations`, `freeform_answer`, `id`, `image`, `normalized_answer`, `rle`
- `test` (test.json, 1329 samples parsed): keys = `conversations`, `id`, `image`, `rle`

## Sample breakdown
### Sample 1
- sample_id: `be0c17beef6331fcfc1edfa16a711157` (`category=count`)
- image: `000298.png`
- RGB path rule: `dataset/DLCV_Final1/val/images/000298.png`
- Depth path rule: `dataset/DLCV_Final1/val/depths/000298_depth.png`
- question path: `conversations[0].value`
- question preview: Among the given buffer masks <mask> <mask> <mask> and pallet masks <mask> <mask> <mask> <mask> <mask>, how many pallets are stored in the leftmost buffer?
- GT answer path: `normalized_answer`, value: `1`
- freeform answer (preview): From the image's perspective, the buffer region [Region 1] is the leftmost buffer region. You can find pallet [Region 6] inside the buffer region [Region 1]. It...
- RLE path: `rle[*].(size, counts)` → 8 regions; ids = implicit list index

### Sample 2
- sample_id: `9629416750ea0cb3e80b92a76e75205a` (`category=distance`)
- image: `000213.png`
- RGB path rule: `dataset/DLCV_Final1/val/images/000213.png`
- Depth path rule: `dataset/DLCV_Final1/val/depths/000213_depth.png`
- question path: `conversations[0].value`
- question preview: Give me the distance from the pallet <mask> to the pallet <mask>.
- GT answer path: `normalized_answer`, value: `8.66`
- freeform answer (preview): The pallet [Region 0] is 8.66 meters away from the pallet [Region 1].
- RLE path: `rle[*].(size, counts)` → 2 regions; ids = implicit list index

### Sample 3
- sample_id: `aff5479b81c95b0194f58dbaaa041332` (`category=left_right`)
- image: `000315.png`
- RGB path rule: `dataset/DLCV_Final1/val/images/000315.png`
- Depth path rule: `dataset/DLCV_Final1/val/depths/000315_depth.png`
- question path: `conversations[0].value`
- question preview: From this viewpoint, does the pallet <mask> appear on the right-hand side of the pallet <mask>?
- GT answer path: `normalized_answer`, value: `left`
- freeform answer (preview): The pallet [Region 0] is to the left of the pallet [Region 1].
- RLE path: `rle[*].(size, counts)` → 2 regions; ids = implicit list index

### Sample 4
- sample_id: `4c0ef335b516b7a7067041093590450c` (`category=mcq`)
- image: `000398.png`
- RGB path rule: `dataset/DLCV_Final1/val/images/000398.png`
- Depth path rule: `dataset/DLCV_Final1/val/depths/000398_depth.png`
- question path: `conversations[0].value`
- question preview: Given the available transporters <mask> <mask> and pallets <mask> <mask> <mask> <mask> <mask> <mask> <mask>, which pallet is the best choice for automated pickup by an empty transp...
- GT answer path: `normalized_answer`, value: `5`
- freeform answer (preview): Among all the transporters, the transporter [Region 0] is empty. The pallet [Region 5] is the closest to transporter [Region 0], so it is the most suitable choi...
- RLE path: `rle[*].(size, counts)` → 9 regions; ids = implicit list index

### Sample 5
- sample_id: `a7759789b1669e64b0b3338fc06204e9` (`category=count`)
- image: `000044.png`
- RGB path rule: `dataset/DLCV_Final1/val/images/000044.png`
- Depth path rule: `dataset/DLCV_Final1/val/depths/000044_depth.png`
- question path: `conversations[0].value`
- question preview: Given the buffer masks <mask> <mask> <mask> and pallet masks <mask> <mask> <mask> <mask> <mask>, what is the count of pallets in the leftmost buffer area?
- GT answer path: `normalized_answer`, value: `1`
- freeform answer (preview): The buffer region [Region 2] is the leftmost buffer region amongall the buffer regions. You can find pallet [Region 4] inside the buffer region [Region 2]. Ther...
- RLE path: `rle[*].(size, counts)` → 8 regions; ids = implicit list index

## Findings
**Finding**: train/val share identical schemas with GT answers, while test only includes problem statements and RLE masks.
**Evidence**:
- be0c17beef6331fcfc1edfa16a711157 (count) → question @ conversations[0].value
- 9629416750ea0cb3e80b92a76e75205a (distance) → question @ conversations[0].value
- aff5479b81c95b0194f58dbaaa041332 (left_right) → question @ conversations[0].value
- 4c0ef335b516b7a7067041093590450c (mcq) → question @ conversations[0].value
- a7759789b1669e64b0b3338fc06204e9 (count) → question @ conversations[0].value
**Impact**: Prompt routing and normalizer logic can consume `category` + `normalized_answer` when available and fall back to model predictions on test.
**Decision needed**: confirm whether evaluation will always trust dataset `category` or if we need a backup router when the field is missing.
