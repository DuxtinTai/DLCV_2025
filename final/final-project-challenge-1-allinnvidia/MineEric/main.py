import os, sys, random, argparse, json
import numpy as np

import torch
import torch.backends.cudnn
from torch.utils.data import DataLoader

from tqdm import tqdm

from Dataloader import SpatialRGPTDataset
from VLM_model import VLMModel

# 設定隨機種子
def set_seed(seed : int):
    print(f'[Info]Set random seed to {seed}')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 解析命令列參數
def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_mode', action='store_true')
    parser.add_argument('--json_file', type=str, default='./DLCV_Final1/val.json')
    parser.add_argument('--image_dir', type=str, default='./DLCV_Final1/val/')
    parser.add_argument('--output_file', type=str, default='./predictions.json')
    parser.add_argument('--lora_model_path', type=str, default='./final_model.pth')
    parser.add_argument('--checkpoint_path', type=str, default='./checkpoint.pth')
    parser.add_argument('--max_new_tokens', type=int, default=128)
    return parser.parse_args()

def save_checkpoint(model, optimizer, step, path="checkpoint.pth"):
    # 只存 QLoRA adapter
    from peft import get_peft_model_state_dict
    adapter_state = get_peft_model_state_dict(model.vl_model)
    torch.save({
        'adapter_state_dict': adapter_state,
        'optimizer_state_dict': optimizer.state_dict(),
        'step': step
    }, path)

def save_model(model, path="final_model.pth"):
    from peft import get_peft_model_state_dict
    adapter_state = get_peft_model_state_dict(model.vl_model)
    torch.save({
        'adapter_state_dict': adapter_state
    }, path)
    print(f"[Info] Saved final model to {path}")

def load_checkpoint(model, optimizer, path="checkpoint.pth"):
    if os.path.exists(path):
        checkpoint = torch.load(path)
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model.vl_model, checkpoint['adapter_state_dict'])
        if checkpoint['optimizer_state_dict'] is not None:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"[Info] Loaded QLoRA adapter checkpoint from {path}, step={checkpoint['step']}")
        return checkpoint['step']
    return 0

def load_model(model, path="final_model.pth"):
    if os.path.exists(path):
        checkpoint = torch.load(path)
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model.vl_model, checkpoint['adapter_state_dict'])
        print(f"[Info] Loaded final model from {path}")

def train(model, device, parser_args):
    model.train()

    print('[Info] Start Loading Dataset')
    dataset = SpatialRGPTDataset(
        json_path=parser_args.json_file,
        image_dir=os.path.join(parser_args.image_dir, 'images'),
        depth_dir=os.path.join(parser_args.image_dir, 'depths'),
    )

    def custom_collate_fn(batch):
        out = {}
        for key in batch[0]:
            if key == 'image':
                out[key] = [d[key] for d in batch]
            else:
                out[key] = torch.utils.data._utils.collate.default_collate([d[key] for d in batch])
        return out

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        collate_fn=custom_collate_fn
    )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print("[Debug]Total trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(f"[Debug]Total trainable parameters: {trainable_params:,} / {total_params:,} "f"({100 * trainable_params / total_params:.2f}%)")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=3e-4,
        weight_decay=0.01
    )

    # 嘗試載入 checkpoint
    if parser_args.checkpoint_path is not None:
        start_step = load_checkpoint(model, optimizer, path=parser_args.checkpoint_path)
        # start_step = 0 # 此處為了跑不同組訓練集直接從頭開始
    else:
        start_step = 0
    
    os.makedirs(os.path.dirname(parser_args.checkpoint_path), exist_ok=True)
    os.makedirs(os.path.dirname(parser_args.lora_model_path), exist_ok=True)

    print('[Info] Start Training')
    for step, batch in enumerate(tqdm(loader, initial=start_step), start=start_step):
        image = batch['image'][0]
        depth = batch['depth'][0]
        mask = batch['masks'][0].numpy()
        question = batch['question'][0]
        category = batch['category'][0]
        freeform_answer = batch['answer'][0]
        normalized_answer = batch['normalized_answer'][0]

        # Chain of Thought prompt格式
        cot_prompt = f"<THINKING> Category: {category}. {freeform_answer}\n<ANSWER> {normalized_answer}"

        outputs = model(
            image=image,
            depth=depth,
            masks=mask,
            question=question,
            answer_text=cot_prompt,
            max_new_tokens=parser_args.max_new_tokens
        )

        loss = outputs.loss
        # if step % 10 == 0:
        #     print(f"[Train] step={step}, loss={loss.item():.4f}", flush=True)

        # if step % 1000 == 0:
        #     prompt_text = getattr(model, 'last_prompt_text', None)
        #     if prompt_text:
        #         print(f"[Prompt] step={step}:\n{prompt_text}")
        #     # 取 logits 最大值作為預測 token
        #     pred_ids = outputs.logits.argmax(-1)
        #     try:
        #         pred_text = model.processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        #         print(f"[Predicted text] step={step}:\n{pred_text}", flush=True)
        #     except Exception as e:
        #         print(f"[Predicted text decode error]: {e}", flush=True)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # 每 50 step 存 checkpoint
        if step % 50 == 0 and step > 0:
            if parser_args.checkpoint_path is not None:
                save_checkpoint(model, optimizer, step, path=parser_args.checkpoint_path)
            else:
                save_checkpoint(model, optimizer, step, path="./checkpoint.pth")

    if parser_args.lora_model_path is not None:
        save_model(model, path=parser_args.lora_model_path)
    else:
        save_model(model, path="./final_model.pth")

def inference(model, parser_args, device):

    if parser_args.lora_model_path is not None:
        load_model(model, path=parser_args.lora_model_path)
    else:
        print("[Fatal] No LoRA model path provided for inference.")
        sys.exit(1)

    model.eval()

    test_dataset = SpatialRGPTDataset(
        json_path=parser_args.json_file,
        image_dir=os.path.join(parser_args.image_dir, 'images'),
        depth_dir=os.path.join(parser_args.image_dir, 'depths'),
    )

    def custom_collate_fn(batch):
        out = {}
        for key in batch[0]:
            if key == 'image':
                out[key] = [d[key] for d in batch]
            else:
                # 遇到 None 直接包成 list
                if any(d[key] is None for d in batch):
                    out[key] = [d[key] for d in batch]
                else:
                    out[key] = torch.utils.data._utils.collate.default_collate([d[key] for d in batch])
        return out

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=custom_collate_fn
    )

    results = []

    print('[Info] Start inference')

    for batch in tqdm(test_dataloader):
        image = batch['image'][0]
        depth = batch['depth'][0]
        mask = batch['masks'][0].numpy()
        question = batch['question'][0]
        sample_id = batch['id'][0]

        with torch.no_grad():
            pred = model(
                image=image,
                depth=depth,
                masks=mask,
                question=question,
                max_new_tokens=parser_args.max_new_tokens
            )

        # 從模型輸出中抽取 <ANSWER> 之後的內容作為 normalized_answer
        norm_ans = pred
        if '<ANSWER>' in pred:
            norm_ans = pred.split('<ANSWER>', 1)[-1].strip().split('\n')[0].strip()
        else:
            print(f"[Warning] <ANSWER> token not found in model output for sample id {sample_id}")
        results.append({
            'id': sample_id,
            'normalized_answer': norm_ans
        })

    # 存結果
    os.makedirs(os.path.dirname(parser_args.output_file), exist_ok=True)
    with open(parser_args.output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f'[Info] Inference done, saved to {parser_args.output_file}')

if __name__ == "__main__":
    # 處理命令列參數
    parser_args = parseArgs()

    # 檢查 PyTorch 版本和 GPU 可用性
    print(f"[Info]PyTorch Version {torch.__version__}")
    if not torch.cuda.is_available():
        print("[Fatal]GPU not available, exiting...")
        sys.exit(1)
    device = torch.device("cuda")

    # 設定隨機種子(學號)
    set_seed(14921097)

    model = VLMModel(device=device)

    model.to(device)

    if parser_args.train_mode:
        train(model, device, parser_args)    
    else:
        inference(model, parser_args, device)

