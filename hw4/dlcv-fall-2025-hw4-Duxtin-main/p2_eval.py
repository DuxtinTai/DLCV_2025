from __future__ import annotations

import argparse
from pathlib import Path

from p2_metrics import evaluate_folder, save_side_by_side


def _format_summary(metrics: dict) -> str:
    lpips_value = metrics.get("lpips", -1.0)
    return (
        f"psnr={metrics['psnr']:.4f} "
        f"ssim={metrics['ssim']:.4f} "
        f"lpips={lpips_value:.4f} "
        f"num_images={metrics['num_images']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate rendered images against GT.")
    parser.add_argument("--gt_dir", required=True, type=Path, help="Directory with ground-truth PNGs.")
    parser.add_argument("--pred_dir", required=True, type=Path, help="Directory with rendered PNGs.")
    parser.add_argument("--device", default="cuda", help="Torch device for LPIPS.")
    parser.add_argument("--vis_dir", type=Path, default=None, help="Optional directory to save GT|prediction pairs.")
    parser.add_argument("--vis_pairs", type=int, default=4, help="How many visualization pairs to save.")
    parser.add_argument("--summary_only", action="store_true", help="Only print the compact metrics line.")
    args = parser.parse_args()

    metrics = evaluate_folder(args.gt_dir, args.pred_dir, device=args.device)
    if args.vis_dir:
        save_side_by_side(args.gt_dir, args.pred_dir, args.vis_dir, max_pairs=args.vis_pairs)

    summary = _format_summary(metrics)
    if not args.summary_only:
        print(f"Evaluated {metrics['num_images']} shared images.")
        print(f"PSNR:  {metrics['psnr']:.4f}")
        print(f"SSIM:  {metrics['ssim']:.4f}")
        lp_value = metrics.get("lpips", -1.0)
        print(f"LPIPS: {lp_value:.4f}")
    print(summary)


if __name__ == "__main__":
    main()
