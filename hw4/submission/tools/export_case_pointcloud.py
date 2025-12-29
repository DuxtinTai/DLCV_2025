import argparse
import os
import sys
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

# Add repo root to import path
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)
DUST3R_ROOT = os.path.join(REPO_ROOT, "dust3r")
if DUST3R_ROOT not in sys.path:
    sys.path.append(DUST3R_ROOT)

from dust3r.utils.device import to_numpy  # type: ignore
from utils import set_random_seeds  # type: ignore
from dust3r_inference import (  # type: ignore
    load_dust3r_model,
    load_samples_from_files,
)
from src.dust3r_runner import run_dust3r_scene  # type: ignore

DEFAULT_IMAGE_SIZE = 480
DEFAULT_BATCH_SIZE = 4
DEFAULT_ALIGN_NITER = 200
DEFAULT_ALIGN_SCHEDULE = "cosine"
DEFAULT_ALIGN_LR = 0.01


def parse_args():
    parser = argparse.ArgumentParser(description="Export DUSt3R point cloud for a single case.")
    parser.add_argument("--index_txt_path", required=True, type=str)
    parser.add_argument("--data_root", required=True, type=str)
    parser.add_argument("--interpolated_dir", default=None, type=str)
    parser.add_argument("--gt_npy_path", required=True, type=str)
    parser.add_argument("--model_path", required=True, type=str)
    parser.add_argument("--case_id", required=True, type=int)
    parser.add_argument("--mode", required=True, choices=["pair", "interp"])
    parser.add_argument("--output_ply_path", required=True, type=str)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def _load_case_sample(args, use_original_endpoints: bool):
    samples = load_samples_from_files(
        args.index_txt_path,
        args.gt_npy_path,
        args.data_root,
        args.interpolated_dir if use_original_endpoints else None,
        use_original_endpoints,
        False,
    )
    target = str(args.case_id)
    for sample in samples:
        if sample["scene_name"] == target:
            return sample
    raise ValueError(f"Case {target} not found in index file.")


def _sequence_for_mode(sample: dict, mode: str) -> Sequence[str]:
    base = sample.get("base_image_paths") or sample["image_paths"]
    if mode == "pair":
        if len(base) < 2:
            raise ValueError("Pair mode requires at least two base images.")
        return list(base[:2])

    candidates = list(sample.get("candidate_frames", []))
    if not candidates:
        raise ValueError("Interpolation mode requires interpolated frames.")
    ordered = sorted(candidates, key=lambda x: x.get("order", 0))
    middle = [c["path"] for c in ordered]
    return [base[0]] + middle + [base[-1]]


def _prepare_scene(model, device: str, image_paths: Sequence[str]):
    if len(image_paths) < 2:
        raise ValueError("Need at least two images to run DUSt3R.")

    scene_graph_type = "complete" if len(image_paths) <= 2 else "swin-1-noncyclic"
    batch_size = max(1, min(DEFAULT_BATCH_SIZE, max(1, len(image_paths) // 2)))
    align_niter = DEFAULT_ALIGN_NITER
    if len(image_paths) > 2:
        align_niter = max(align_niter, max(200, DEFAULT_ALIGN_NITER * 2))

    scene, _ = run_dust3r_scene(
        model=model,
        image_paths=image_paths,
        device=device,
        image_size=DEFAULT_IMAGE_SIZE,
        batch_size=batch_size,
        align_niter=align_niter,
        align_schedule=DEFAULT_ALIGN_SCHEDULE,
        align_lr=DEFAULT_ALIGN_LR,
        verbose=False,
        scene_graph_type=scene_graph_type,
        scene_name=image_paths[0],
    )
    return scene


def _safe_empty_cuda_cache():
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.empty_cache()
    except RuntimeError:
        pass


def _ensure_list(obj):
    if obj is None:
        return []
    if isinstance(obj, (list, tuple)):
        return list(obj)
    return [obj]


def _flatten_points(
    pts_list: Sequence[np.ndarray],
    mask_list: Sequence[np.ndarray],
    color_list: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    all_pts: List[np.ndarray] = []
    all_colors: List[np.ndarray] = []

    num_entries = len(pts_list)
    for idx in range(num_entries):
        pts = np.asarray(pts_list[idx])
        mask = np.asarray(mask_list[idx]) if idx < len(mask_list) and mask_list[idx] is not None else None
        colors = None
        if color_list and idx < len(color_list) and color_list[idx] is not None:
            colors = np.asarray(color_list[idx])

        if pts.ndim == 4:
            pts = pts.reshape(-1, pts.shape[-1])
        elif pts.ndim == 3:
            if pts.shape[2] != 3:
                pts = pts.reshape(-1, pts.shape[-1])
            else:
                pts = pts.reshape(-1, 3)
        else:
            pts = pts.reshape(-1, pts.shape[-1])

        if mask is not None:
            mask = mask.reshape(-1).astype(bool)
            pts = pts[mask]

        color_vals = None
        if colors is not None:
            if colors.ndim == 3 and colors.shape[0] == 3:
                colors = np.transpose(colors, (1, 2, 0))
            color_vals = colors.reshape(-1, colors.shape[-1])
            if mask is not None:
                color_vals = color_vals[mask]
            if color_vals.shape[1] > 3:
                color_vals = color_vals[:, :3]

        all_pts.append(pts)
        if color_vals is not None:
            all_colors.append(color_vals)

    combined_pts = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 3))
    combined_colors = np.concatenate(all_colors, axis=0) if all_colors else None
    return combined_pts, combined_colors


def _write_ply(path: str, points: np.ndarray, colors: np.ndarray | None):
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for idx, pt in enumerate(points):
            line = f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f}"
            if colors is not None:
                col = np.clip(colors[idx], 0, 1)
                if col.max() > 1.5:
                    col = np.clip(col, 0, 255) / 255.0
                rgb = (col * 255).astype(np.uint8)
                line += f" {int(rgb[0])} {int(rgb[1])} {int(rgb[2])}"
            f.write(line + "\n")


def main():
    args = parse_args()
    if args.mode == "interp" and not args.interpolated_dir:
        raise ValueError("--interpolated_dir is required for interp mode.")

    set_random_seeds(args.seed)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available. Falling back to CPU.")
        device = "cpu"
    model = load_dust3r_model(device, args.model_path)
    model.eval()
    cpu_model: Optional[torch.nn.Module] = None

    use_original = args.mode == "interp"
    sample = _load_case_sample(args, use_original)
    image_paths = _sequence_for_mode(sample, args.mode)
    try:
        scene = _prepare_scene(model, device, image_paths)
    except RuntimeError as exc:
        if device == "cuda":
            print(f"[WARN] CUDA failure ({exc}). Retrying case {args.case_id} on CPU...")
            _safe_empty_cuda_cache()
            cpu_model = load_dust3r_model("cpu", args.model_path)
            cpu_model.eval()
            scene = _prepare_scene(cpu_model, "cpu", image_paths)
        else:
            raise

    pts_raw = to_numpy(scene.get_pts3d())
    masks_raw = to_numpy(scene.get_masks())
    colors_raw = to_numpy(scene.imgs)

    pts_list = _ensure_list(pts_raw)
    mask_list = _ensure_list(masks_raw)
    color_list = _ensure_list(colors_raw)

    points, colors = _flatten_points(pts_list, mask_list, color_list)
    if points.size == 0:
        raise RuntimeError("No valid 3D points were produced.")

    _write_ply(args.output_ply_path, points, colors)
    print(f"Saved PLY with {len(points)} points to {args.output_ply_path}")


if __name__ == "__main__":
    main()
