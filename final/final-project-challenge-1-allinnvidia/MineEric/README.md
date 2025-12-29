# QLoRA fine-tune + Chain of thought(CoT) + Spatial Tokens V2
## Val Acc = 61%

## Setup
- Python 3.11 with CUDA-capable PyTorch preferred.
- Install deps from requirements.txt
- `pip install -r requirements.txt`

## Checkpoints
- The program will automatically download the Qwen3-VL 4B backbone from HF.
- The QLoRA fine tune adapter is located in V1/ and V2/. Because the file is very small (about 17MB), it is directly built into these locations, so no additional download is required.

## Run Train
- `bash MineEric_Train.sh $1 $2 $3`
- $1: json file path(ex: ./DLCV_Final1/train.json)
- $2: Image folder path, which contains the images and depths folders(ex: ./DLCV_Final1/train/)
- $3: Trained QLoRA weights output path(ex: ./V2/final_model.pth)

## Run inference
- `bash MineEric_Train.sh $1 $2 $3`
- $1: json file path(ex: ./DLCV_Final1/test.json)
- $2: Image folder path, which contains the images and depths folders(ex: ./DLCV_Final1/test/)
- $3: Output predition json file(ex: ./preditions.json)
- ($4: Trained QLoRA weights path. The default is my pre-trained ./V2/final_model.pth)

## Notes
- Predictions are written as JSON to the requested output path.