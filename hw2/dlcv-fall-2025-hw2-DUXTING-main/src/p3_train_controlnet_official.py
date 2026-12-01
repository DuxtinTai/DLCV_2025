#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train ControlNet using official architecture (SD1.5 + cldm)
- dataset: Fill50K
- base: control_sd15_ini.ckpt
- optimized for stability and low VRAM usage
"""
import os, json, torch, pytorch_lightning as pl, gc
from torch.utils.data import DataLoader
from cldm.logger import ImageLogger
from cldm.model import create_model, load_state_dict
from tutorial_dataset import MyDataset


# ============================================================
#  Utility
# ============================================================
def cleanup_memory():
    gc.collect()
    torch.cuda.empty_cache()


# ============================================================
#  Main
# ============================================================
def main(args):
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"[Info] Saving checkpoints to {args.save_dir}")

    # --- Load ControlNet model ---
    model = create_model("./ControlNet/models/cldm_v15.yaml").cpu()
    sdict = load_state_dict(args.control_ini, location='cpu')
    sdict = {k: v for k, v in sdict.items() if "position_ids" not in k}
    model.load_state_dict(sdict, strict=False)

    # --- basic training setup ---
    model.learning_rate = args.lr
    model.sd_locked = True
    model.only_mid_control = False  # 可改 True 來進一步省 VRAM

    # --- Dataset & Dataloader ---
    default_path = "./training/fill50k"
    os.makedirs("./training", exist_ok=True)
    if not os.path.exists(default_path):
        os.symlink(os.path.abspath(args.img_dir), default_path)

    trainset = MyDataset()
    trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=0)  # ⚙️ 關掉多 worker

    # --- Logger & Trainer ---
    logger = ImageLogger(batch_frequency=args.preview_every)

    class MemoryCleaner(pl.Callback):
        def on_train_epoch_end(self, trainer, pl_module):
            cleanup_memory()
            print(f"[Epoch {trainer.current_epoch}] GPU cache cleared.")

    trainer = pl.Trainer(
        gpus=[0],                    # 單 GPU 模式
        precision=32,                # 半精度
        max_epochs=args.epochs,
        limit_val_batches=0,         # 不跑 validation loop
        default_root_dir=args.save_dir,
        callbacks=[logger, MemoryCleaner()],
        log_every_n_steps=50
    )

    # --- Train ---
    try:
        trainer.fit(model, trainloader)
    except RuntimeError as e:
        print("[Error] Training stopped due to RuntimeError:", e)
    finally:
        cleanup_memory()

    print(f"[Done] Training finished. Checkpoints saved in {args.save_dir}")


# ============================================================
#  Entry
# ============================================================
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_json", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--teacher_pth", required=True)
    ap.add_argument("--control_ini", required=True, help="initialized control_sd15_ini.ckpt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--save_dir", type=str, default="./ckpt_official")
    ap.add_argument("--preview_json", type=str, default=None)
    ap.add_argument("--preview_every", type=int, default=300)
    ap.add_argument("--preview_samples", type=int, default=8)
    ap.add_argument("--preview_steps", type=int, default=30)
    ap.add_argument("--preview_scale", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()
    main(args)
