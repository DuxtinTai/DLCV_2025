import argparse
import json
import os
import sys
from typing import Dict

import numpy as np
import torch

# Allow importing project-local modules when launched from repo root
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from metrics import calculate_relative_error_c2w_inputs  # type: ignore
from utils import get_c2w_rotation_from_gt_dict, get_c2w_translation_from_gt_dict  # type: ignore


def parse_args():
    parser = argparse.ArgumentParser(description="Compare MRE using pair vs interpolated predictions.")
    parser.add_argument("--gt_npy_path", required=True, type=str)
    parser.add_argument("--pair_pose_path", required=True, type=str)
    parser.add_argument("--interp_pose_path", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    return parser.parse_args()


def _load_gt_dict(path: str) -> Dict[int, dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"GT file not found: {path}")
    data = np.load(path, allow_pickle=True).item()
    return {int(k): v for k, v in data.items()}


def _load_pred_dict(path: str) -> Dict[str, np.ndarray]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prediction file not found: {path}")
    data = np.load(path, allow_pickle=True).item()
    return {str(k): v for k, v in data.items()}


def _read_gt_pose(gt_raw: dict, device: torch.device) -> torch.Tensor:
    if gt_raw is None:
        raise ValueError("Missing GT entry for sample.")
    gt_c2w_rot1 = get_c2w_rotation_from_gt_dict(gt_raw["img1"])
    gt_c2w_rot2 = get_c2w_rotation_from_gt_dict(gt_raw["img2"])
    gt_rot = np.stack([gt_c2w_rot1, gt_c2w_rot2], axis=0)

    gt_tvec1 = get_c2w_translation_from_gt_dict(gt_raw["img1"], gt_c2w_rot1)
    gt_tvec2 = get_c2w_translation_from_gt_dict(gt_raw["img2"], gt_c2w_rot2)
    if gt_tvec1 is None or gt_tvec2 is None:
        gt_tvec = np.full((2, 3), np.nan, dtype=np.float64)
    else:
        gt_tvec = np.stack([gt_tvec1, gt_tvec2], axis=0)

    gt_rot_tensor = torch.from_numpy(gt_rot).to(device=device, dtype=torch.float64)
    gt_t_tensor = torch.from_numpy(gt_tvec).to(device=device, dtype=torch.float64).unsqueeze(-1)
    add_row = torch.tensor([0, 0, 0, 1], device=device, dtype=torch.float64).expand(2, 1, 4)
    gt_c2w_pair = torch.cat([gt_rot_tensor, gt_t_tensor], dim=2)
    gt_c2w_4x4 = torch.cat([gt_c2w_pair, add_row], dim=1)
    return gt_c2w_4x4


def _compute_rotation_error(pred: np.ndarray, gt: torch.Tensor, device: torch.device) -> float:
    pred_tensor = torch.from_numpy(pred).to(device=device, dtype=torch.float64)
    r_err, _ = calculate_relative_error_c2w_inputs(pred_tensor, gt)
    return float(r_err.item()) if torch.is_tensor(r_err) else float(r_err)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gt_dict = _load_gt_dict(args.gt_npy_path)
    pair_pred = _load_pred_dict(args.pair_pose_path)
    interp_pred = _load_pred_dict(args.interp_pose_path)

    case_ids = sorted(gt_dict.keys())
    for cid in case_ids:
        gt_entry = gt_dict[cid]
        gt_pose = _read_gt_pose(gt_entry, device)

        cid_str = str(cid)
        if cid_str not in pair_pred or cid_str not in interp_pred:
            print(f"CASE {cid_str}: missing predictions. Skipping.", flush=True)
            continue

        try:
            pair_r = _compute_rotation_error(pair_pred[cid_str], gt_pose, device)
            interp_r = _compute_rotation_error(interp_pred[cid_str], gt_pose, device)
        except Exception as exc:
            print(f"CASE {cid_str}: error computing rotation metrics ({exc}). Skipping.", flush=True)
            continue

        out_path = os.path.join(args.output_dir, f"{cid_str}.json")
        payload = {
            "id": cid,
            "pair": {"R_err_deg": pair_r},
            "interp": {"R_err_deg": interp_r},
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        pair_r_str = f"{pair_r:.3f}" if not np.isnan(pair_r) else "nan"
        interp_r_str = f"{interp_r:.3f}" if not np.isnan(interp_r) else "nan"
        print(f"CASE {cid_str:>4}: pair(R={pair_r_str}), interp(R={interp_r_str})", flush=True)


if __name__ == "__main__":
    main()
