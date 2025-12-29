from __future__ import annotations

from typing import Sequence

import torch

from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference
from dust3r.utils.image import load_images


def _is_illegal_mem_error(err: Exception) -> bool:
    return isinstance(err, RuntimeError) and "illegal memory access" in str(err).lower()


def _infer_alignment_mode(num_images: int) -> GlobalAlignerMode:
    """
    Decide which DUSt3R alignment mode to use.

    PairViewer is enough for two images (no need for global optimization),
    while longer sequences benefit from the point-cloud optimizer.
    """
    if num_images < 2:
        raise ValueError("DUSt3R inference needs at least two images.")
    return (
        GlobalAlignerMode.PairViewer
        if num_images == 2
        else GlobalAlignerMode.PointCloudOptimizer
    )


def run_dust3r_scene(
    model,
    image_paths: Sequence[str],
    device: str,
    image_size: int,
    batch_size: int,
    align_niter: int,
    align_schedule: str,
    align_lr: float,
    *,
    verbose: bool = False,
    scene_graph_type: str = "complete",
    scene_name: str | None = None,
    preloaded_images: Sequence[dict] | None = None,
):
    """
    Execute the DUSt3R pipeline on a list of image paths and return the aligned scene.

    Args:
        model: Loaded DUSt3R model.
        image_paths: Ordered iterable of absolute image paths for the scene.
        device: Torch device string.
        image_size: Resize long edge before feeding DUSt3R.
        batch_size: Mini-batch size for DUSt3R inference.
        align_niter: Iterations for global alignment.
        align_schedule: LR schedule for the aligner.
        align_lr: Learning rate for the aligner.
        verbose: Whether to print DUSt3R verbose logs.

    Returns:
        DUSt3R scene object with poses, points and intrinsics ready to be queried, and a flag
        indicating if global alignment was executed.
    """
    if preloaded_images is not None:
        images = [dict(entry) for entry in preloaded_images]
    else:
        images = load_images(list(image_paths), size=image_size, verbose=verbose)
    if not images:
        raise ValueError("No valid images were loaded for DUSt3R inference.")
    _validate_loaded_images(images, scene_name)

    graph_pairs = make_pairs(
        images,
        scene_graph=scene_graph_type,
        prefilter=None,
        symmetrize=True,
    )

    # Clamp batch size so it never exceeds number of pairs and is >=1.
    clamped_batch_size = max(1, min(batch_size, len(graph_pairs)))

    dust3r_output = inference(
        graph_pairs,
        model,
        device,
        batch_size=clamped_batch_size,
        verbose=verbose,
    )

    align_mode = _infer_alignment_mode(len(images))

    def _safe_empty_cache():
        if not torch.cuda.is_available():
            return
        try:
            torch.cuda.empty_cache()
        except RuntimeError as err:
            if "illegal memory access" in str(err).lower():
                print("[WARN] CUDA empty_cache failed due to illegal memory access. Continuing without clearing cache.")
            else:
                raise

    def _build_scene(target_device):
        try:
            current_scene = global_aligner(
                dust3r_output,
                device=target_device,
                mode=align_mode,
                verbose=verbose,
            )
        except RuntimeError as err:
            if _is_illegal_mem_error(err):
                sample_label = scene_name or "unknown"
                print(f"[WARN] global_aligner failed for sample {sample_label} due to illegal memory access.")
            raise
        did_align = False
        if align_mode == GlobalAlignerMode.PointCloudOptimizer:
            if _scene_has_invalid_tensors(current_scene):
                print(f"[WARN] Sample {scene_name or 'unknown'} contains NaN/Inf tensors — skipping global alignment.")
            else:
                try:
                    current_scene.compute_global_alignment(
                        init="mst",
                        niter=align_niter,
                        schedule=align_schedule,
                        lr=align_lr,
                    )
                except RuntimeError as err:
                    if _is_illegal_mem_error(err):
                        sample_label = scene_name or "unknown"
                        print(f"[WARN] compute_global_alignment failed for sample {sample_label} due to illegal memory access.")
                    raise
                did_align = True
        return current_scene, did_align

    def _should_retry_on_cpu(err: RuntimeError) -> bool:
        if not isinstance(err, RuntimeError):
            return False
        if not (isinstance(device, str) and device.startswith("cuda") and torch.cuda.is_available()):
            return False
        if _is_illegal_mem_error(err):
            return False
        message = str(err).lower()
        return "device-side assert" in message

    try:
        scene, alignment_performed = _build_scene(device)
    except RuntimeError as err:
        if _should_retry_on_cpu(err):
            sample_label = scene_name or "unknown"
            print(f"[WARN] Global alignment crashed on CUDA for sample {sample_label} ({err}). Retrying on CPU...")
            _safe_empty_cache()
            scene, alignment_performed = _build_scene("cpu")
        else:
            raise

    return scene, alignment_performed


def _validate_loaded_images(images, scene_name):
    for entry in images:
        tensor = entry.get('img')
        if tensor is None or tensor.numel() == 0:
            raise ValueError(f"Invalid image tensor encountered for sample {scene_name}.")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Image tensor for sample {scene_name} contains NaN/Inf values.")


def _scene_has_invalid_tensors(scene) -> bool:
    tensors_to_check = []
    try:
        tensors_to_check.append(scene.get_pts3d())
    except Exception:
        pass
    try:
        tensors_to_check.append(scene.get_im_poses())
    except Exception:
        pass
    for item in tensors_to_check:
        if item is None:
            continue
        if isinstance(item, (list, tuple)):
            for tensor in item:
                if tensor is not None and not torch.isfinite(tensor).all():
                    return True
        elif isinstance(item, torch.Tensor):
            if not torch.isfinite(item).all():
                return True
    return False


__all__ = ["run_dust3r_scene"]
