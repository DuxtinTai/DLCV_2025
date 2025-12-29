from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
import os
from pathlib import Path
from typing import Tuple

from p2_metrics import evaluate_folder, save_side_by_side

REPO_ROOT = Path(__file__).resolve().parent
INSTANTSPLAT_DIR = REPO_ROOT / "InstantSplat"
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")


def _str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("true", "t", "1", "yes", "y"):
        return True
    if value in ("false", "f", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def _log(msg: str) -> None:
    print(f"[p2_runner] {msg}")


def _run_cmd(cmd: list[str], cwd: Path) -> None:
    printable = " ".join(shlex.quote(str(token)) for token in cmd)
    _log(f"Running: (cd {cwd}) {printable}")
    subprocess.run(cmd, cwd=cwd, check=True)


def _sparse_ready(data_root: Path, n_views: int) -> bool:
    sparse_dir = data_root / f"sparse_{n_views}" / "0"
    return sparse_dir.exists() and (sparse_dir / "images.txt").exists()


def _init_geometry(args, data_root: Path, model_dir: Path) -> None:
    cmd = [
        sys.executable,
        "init_geo.py",
        "-s",
        str(data_root),
        "-m",
        str(model_dir),
        "--n_views",
        str(args.n_views),
        "--focal_avg",
        "--co_vis_dsp",
        "--conf_aware_ranking",
    ]
    _run_cmd(cmd, INSTANTSPLAT_DIR)


def _final_checkpoint(model_dir: Path, iterations: int) -> Path:
    return model_dir / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"


def _train_model(args, data_root: Path, model_dir: Path) -> None:
    final_lr = args.learning_rate * args.lr_final_factor
    cmd = [
        sys.executable,
        "train.py",
        "-s",
        str(data_root),
        "-m",
        str(model_dir),
        "-r",
        "1",
        "--n_views",
        str(args.n_views),
        "--iterations",
        str(args.num_iterations),
        "--position_lr_init",
        str(args.learning_rate),
        "--position_lr_final",
        str(final_lr),
        "--densify_from_iter",
        str(args.densify_start),
        "--densification_interval",
        str(args.densify_every),
        "--densify_until_iter",
        str(args.densify_until),
        "--test_iterations",
        str(args.num_iterations),
        "--pp_optimizer",
        "--optim_pose",
    ]
    _run_cmd(cmd, INSTANTSPLAT_DIR)


def _render_test(args, data_root: Path, model_dir: Path) -> Tuple[Path, Path]:
    cmd = [
        sys.executable,
        "render.py",
        "-s",
        str(data_root),
        "-m",
        str(model_dir),
        "--n_views",
        str(args.n_views),
        "--iterations",
        str(args.num_iterations),
        "--eval",
        "--skip_train",
    ]
    _run_cmd(cmd, INSTANTSPLAT_DIR)
    renders_dir = model_dir / "test" / f"ours_{args.num_iterations}" / "renders"
    gt_dir = model_dir / "test" / f"ours_{args.num_iterations}" / "gt"
    return renders_dir, gt_dir


def _copy_predictions(src_dir: Path, dst_dir: Path, clean: bool = True) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if clean:
        for existing in dst_dir.glob("*.png"):
            existing.unlink()
    copied = 0
    for image_path in sorted(src_dir.glob("*.png")):
        shutil.copy2(image_path, dst_dir / image_path.name)
        copied += 1
    return copied


def _maybe_eval(args, output_dir: Path) -> None:
    if not args.eval_gt_dir:
        return
    gt_dir = Path(args.eval_gt_dir).resolve()
    metrics = evaluate_folder(gt_dir, output_dir, device=args.eval_device)
    _log(
        f"Metrics over {metrics['num_images']} images: "
        f"PSNR={metrics['psnr']:.4f}, SSIM={metrics['ssim']:.4f}, LPIPS={metrics['lpips']:.4f}"
    )
    if args.vis_output:
        save_side_by_side(gt_dir, output_dir, Path(args.vis_output), max_pairs=args.vis_max_pairs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train InstantSplat and render sparse-view novel images.")
    parser.add_argument("--data_root", required=True, type=Path, help="Directory with P2 data (images + COLMAP).")
    parser.add_argument("--output_dir", required=True, type=Path, help="Where to copy rendered test PNGs.")
    parser.add_argument("--learning_rate", type=float, default=1.6e-4, help="Initial position learning rate.")
    parser.add_argument("--lr_final_factor", type=float, default=0.01, help="Multiplier applied to final LR.")
    parser.add_argument("--num_iterations", type=int, default=12000, help="Number of training iterations.")
    parser.add_argument("--densify_start", type=int, default=1000, help="Iteration to start densification.")
    parser.add_argument("--densify_every", type=int, default=250, help="Densification interval.")
    parser.add_argument("--densify_until", type=int, default=6000, help="Iteration to stop densification.")
    parser.add_argument("--n_views", type=int, default=3, help="How many input views are available.")
    parser.add_argument("--workspace_root", type=Path, default=REPO_ROOT / "outputs" / "p2_runs", help="Folder for checkpoints/logs.")
    parser.add_argument("--run_name", default="default", help="Name for this run (used inside workspace_root).")
    parser.add_argument("--skip_init", action="store_true", help="Skip MASt3R initialization even if sparse data missing.")
    parser.add_argument("--force_init", action="store_true", help="Always rerun MASt3R initialization.")
    parser.add_argument(
        "--force_retrain",
        type=_str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Set to true to always retrain even if checkpoints exist.",
    )
    parser.add_argument("--skip_render", action="store_true", help="Skip rendering and reuse existing outputs.")
    parser.add_argument("--keep_existing_output", action="store_true", help="Do not delete existing PNGs in output_dir.")
    parser.add_argument("--eval_gt_dir", type=Path, default=None, help="Optional GT folder for evaluation.")
    parser.add_argument("--eval_device", default="cuda", help="Torch device used for LPIPS.")
    parser.add_argument("--vis_output", type=Path, default=None, help="Directory to save GT|prediction visualizations.")
    parser.add_argument("--vis_max_pairs", type=int, default=4, help="Number of visualization pairs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    workspace_root = args.workspace_root.resolve()
    workspace_root.mkdir(parents=True, exist_ok=True)
    run_workspace = workspace_root / args.run_name
    model_dir = run_workspace / "model"
    if args.force_retrain and model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not INSTANTSPLAT_DIR.exists():
        raise FileNotFoundError(f"InstantSplat directory not found at {INSTANTSPLAT_DIR}")

    sparse_ready = _sparse_ready(data_root, args.n_views)
    if args.force_init or (not sparse_ready and not args.skip_init):
        _log("Running MASt3R-based initialization.")
        _init_geometry(args, data_root, model_dir)
        sparse_ready = True
    elif sparse_ready:
        _log("Existing sparse reconstruction detected; skipping init.")
    else:
        _log("Sparse inputs missing but init skipped; training may fail.")

    checkpoint_path = _final_checkpoint(model_dir, args.num_iterations)
    if not checkpoint_path.exists() or args.force_retrain:
        _log("Starting training.")
        _train_model(args, data_root, model_dir)
    else:
        _log(f"Reusing existing checkpoint at {checkpoint_path}.")

    renders_dir = model_dir / "test" / f"ours_{args.num_iterations}" / "renders"
    gt_dir = model_dir / "test" / f"ours_{args.num_iterations}" / "gt"
    if not renders_dir.exists() or not any(renders_dir.glob("*.png")):
        if args.skip_render:
            raise FileNotFoundError("Requested to skip rendering but no renders are available.")
        _log("Rendering test cameras.")
        renders_dir, gt_dir = _render_test(args, data_root, model_dir)
    elif args.skip_render:
        _log("Reusing existing rendered outputs.")

    copied = _copy_predictions(renders_dir, output_dir, clean=not args.keep_existing_output)
    _log(f"Copied {copied} predictions into {output_dir}.")

    if args.eval_gt_dir:
        _maybe_eval(args, output_dir)


if __name__ == "__main__":
    main()
