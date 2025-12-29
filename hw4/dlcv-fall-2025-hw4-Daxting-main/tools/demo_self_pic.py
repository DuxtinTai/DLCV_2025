import argparse
import json
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dust3r") not in sys.path:
    sys.path.insert(0, str(ROOT / "dust3r"))

from dust3r.utils.device import to_numpy  # type: ignore
from dust3r_inference import load_dust3r_model  # type: ignore
from src.dust3r_runner import run_dust3r_scene  # type: ignore


def parse_args():
    parser = argparse.ArgumentParser(description="DUSt3R self-demo using three personal images.")
    default_model = ROOT / "dust3r/checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"
    default_output = ROOT / "results/self_demo"
    parser.add_argument("--model_path", type=str, default=str(default_model))
    parser.add_argument("--output_dir", type=str, default=str(default_output))
    parser.add_argument("--device", type=str, choices=["cuda", "cpu", "auto"], default="auto")
    return parser.parse_args()


def _ensure_images_exist(paths: Sequence[Path]) -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        print("[Self Demo] Missing required images:")
        for path in missing:
            print(f" - {path}")
        sys.exit(1)


def _prepare_scene(model, device: str, image_paths: List[str]):
    scene, _ = run_dust3r_scene(
        model=model,
        image_paths=image_paths,
        device=device,
        image_size=480,
        batch_size=2,
        align_niter=300,
        align_schedule="cosine",
        align_lr=0.01,
        verbose=False,
        scene_graph_type="swin-1-noncyclic",
        scene_name="self_demo",
    )
    return scene


def _flatten_pointcloud(scene) -> Tuple[np.ndarray, np.ndarray | None]:
    pts_raw = to_numpy(scene.get_pts3d())
    masks_raw = to_numpy(scene.get_masks())
    colors_raw = to_numpy(scene.imgs)

    pts_list = pts_raw if isinstance(pts_raw, list) else [pts_raw]
    mask_list = masks_raw if isinstance(masks_raw, list) else [masks_raw]
    color_list = colors_raw if isinstance(colors_raw, list) else [colors_raw]

    all_pts = []
    all_colors = []
    for idx, pts in enumerate(pts_list):
        pts = np.asarray(pts)
        mask = None
        if idx < len(mask_list) and mask_list[idx] is not None:
            mask = np.asarray(mask_list[idx]).astype(bool)
        colors = None
        if idx < len(color_list) and color_list[idx] is not None:
            colors = np.asarray(color_list[idx])

        pts = pts.reshape(-1, pts.shape[-1])
        if mask is not None:
            mask = mask.reshape(-1)
            pts = pts[mask]

        if colors is not None:
            colors = colors.reshape(-1, colors.shape[-1])
            if mask is not None:
                colors = colors[mask]
            if colors.shape[1] > 3:
                colors = colors[:, :3]
        all_pts.append(pts)
        if colors is not None:
            all_colors.append(colors)

    merged_pts = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 3))
    merged_colors = np.concatenate(all_colors, axis=0) if all_colors else None
    return merged_pts, merged_colors


def _write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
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
    img_dir = ROOT / "self_pic"
    image_paths = [img_dir / f"frame{i}.jpg" for i in (1, 2, 3)]
    _ensure_images_exist(image_paths)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[Self Demo] CUDA requested but not available. Falling back to CPU.")
        device = "cpu"

    model = load_dust3r_model(device, args.model_path)
    model.eval()

    str_paths = [str(p) for p in image_paths]
    scene = _prepare_scene(model, device, str_paths)
    points, colors = _flatten_pointcloud(scene)
    if len(points) == 0:
        print("[Self Demo] No valid points reconstructed. Exiting.")
        return 1

    output_dir = Path(args.output_dir)
    output_ply = output_dir / "self_demo_pointcloud.ply"
    _write_ply(output_ply, points, colors)

    poses = []
    for idx, pose_tensor in enumerate(scene.get_im_poses()):
        mat = pose_tensor.detach().cpu().numpy()
        rot = mat[:3, :3].tolist()
        trans = mat[:3, 3].tolist()
        poses.append(
            {
                "frame": idx + 1,
                "image": str_paths[idx] if idx < len(str_paths) else f"frame_{idx+1}",
                "rotation": rot,
                "translation": trans,
            }
        )
    pose_json = output_dir / "self_demo_poses.json"
    pose_json.parent.mkdir(parents=True, exist_ok=True)
    with pose_json.open("w", encoding="utf-8") as f:
        json.dump({"poses": poses}, f, indent=2)

    print(f"[Self Demo] Loaded 3 self images from: {img_dir}")
    print(f"[Self Demo] Device used: {device}")
    print(f"[Self Demo] Exported point cloud to: {output_ply}")
    print(f"[Self Demo] Saved pose summary to: {pose_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
