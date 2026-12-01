from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch

try:
    import lpips  # type: ignore

    _LPIPS_AVAILABLE = True
except ImportError:
    lpips = None  # type: ignore
    _LPIPS_AVAILABLE = False

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _load_image(path: Path, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Loads an RGB image and scales to [0, 1]."""
    image = Image.open(path).convert("RGB")
    if target_size is not None and image.size != target_size:
        image = image.resize(target_size, Image.BICUBIC)
    array = np.asarray(image).astype(np.float32) / 255.0
    return array


def compute_psnr_ssim(gt: np.ndarray, pred: np.ndarray) -> Tuple[float, float]:
    """Returns PSNR and SSIM between two RGB images in [0, 1]."""
    psnr = peak_signal_noise_ratio(gt, pred, data_range=1.0)
    ssim = structural_similarity(gt, pred, channel_axis=-1, data_range=1.0)
    return psnr, ssim


def _prepare_lpips_model(device: str = "cuda"):
    if not _LPIPS_AVAILABLE:
        warnings.warn("lpips is not installed; LPIPS scores will be reported as -1.", RuntimeWarning)
        return None
    model = lpips.LPIPS(net="alex")
    model = model.to(device)
    model.eval()
    return model


def compute_lpips(gt: np.ndarray, pred: np.ndarray, model, device: str = "cuda") -> float:
    """Computes LPIPS using an initialized model."""
    if model is None:
        return -1.0
    gt_tensor = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    pred_tensor = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    gt_tensor = gt_tensor.to(device)
    pred_tensor = pred_tensor.to(device)
    with torch.no_grad():
        score = model(gt_tensor, pred_tensor)
    return float(score.item())


def _gather_images(directory: Path) -> Dict[str, Path]:
    files = {}
    for path in directory.iterdir():
        if path.suffix.lower() in IMAGE_EXTS and path.is_file():
            files[path.name] = path
    return files


def evaluate_folder(gt_dir: Path, pred_dir: Path, device: str = "cuda") -> Dict[str, float]:
    """Evaluates PSNR, SSIM, and LPIPS for matching image names."""
    gt_dir = Path(gt_dir)
    pred_dir = Path(pred_dir)
    gt_images = _gather_images(gt_dir)
    pred_images = _gather_images(pred_dir)

    shared_names = sorted(set(gt_images).intersection(pred_images))
    if not shared_names:
        raise ValueError(f"No overlapping images between {gt_dir} and {pred_dir}.")

    lpips_model = _prepare_lpips_model(device) if _LPIPS_AVAILABLE else None
    psnr_values: list[float] = []
    ssim_values: list[float] = []
    lpips_values: list[float] = []

    for name in shared_names:
        gt_img = _load_image(gt_images[name])
        pred_img = _load_image(pred_images[name], target_size=(gt_img.shape[1], gt_img.shape[0]))
        psnr, ssim = compute_psnr_ssim(gt_img, pred_img)
        psnr_values.append(psnr)
        ssim_values.append(ssim)
        lp_value = compute_lpips(gt_img, pred_img, lpips_model, device=device)
        lpips_values.append(lp_value)

    metrics = {
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
        "num_images": len(shared_names),
    }
    if lpips_model is None:
        metrics["lpips"] = -1.0
    else:
        metrics["lpips"] = float(np.mean(lpips_values))
    return metrics


def save_side_by_side(
    gt_dir: Path,
    pred_dir: Path,
    output_dir: Path,
    max_pairs: int = 4,
    image_names: Optional[Iterable[str]] = None,
) -> None:
    """Saves concatenated GT | prediction images for quick visualization."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_dir = Path(gt_dir)
    pred_dir = Path(pred_dir)
    gt_images = _gather_images(gt_dir)
    pred_images = _gather_images(pred_dir)

    if image_names is None:
        names = sorted(set(gt_images).intersection(pred_images))
    else:
        names = [name for name in image_names if name in gt_images and name in pred_images]

    for idx, name in enumerate(names[:max_pairs]):
        gt_img = Image.open(gt_images[name]).convert("RGB")
        pred_img = Image.open(pred_images[name]).convert("RGB").resize(gt_img.size, Image.BICUBIC)
        width = gt_img.width + pred_img.width
        height = max(gt_img.height, pred_img.height)
        canvas = Image.new("RGB", (width, height))
        canvas.paste(gt_img, (0, 0))
        canvas.paste(pred_img, (gt_img.width, 0))
        canvas.save(output_dir / f"vis_{idx:02d}.png")
