import os
import sys
import json
import torch
import numpy as np
import logging
import warnings
import gc
import traceback
from typing import Dict, List, Optional, Sequence
from PIL import Image
from tqdm import tqdm
import glob
from utils import closed_form_inverse_se3

# --- Dust3R imports & Local Imports ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


DUST3R_PARENT_DIR = os.path.join(SCRIPT_DIR, 'dust3r')
if DUST3R_PARENT_DIR not in sys.path:
    sys.path.append(DUST3R_PARENT_DIR)



# --- Dust3R imports & Local Imports ---
# Now, all imports should be from 'dust3r.xxx' instead of 'dust3r.dust3r.xxx'
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.cloud_opt import init_im_poses
from dust3r.utils.image import load_images


from utils import get_c2w_rotation_from_gt_dict, get_c2w_translation_from_gt_dict



from args import parse_args
from metrics import calculate_relative_error_c2w_inputs, print_summary_report
from utils import set_random_seeds
from src.dust3r_runner import run_dust3r_scene
# --- Global Setup ---
# ... (Keep logging/warnings/precision setup) ...


def load_dust3r_model(device, model_path_arg):
    print(f"Initializing Dust3R model from {model_path_arg}...")
    model_name = model_path_arg
    model = AsymmetricCroCo3DStereo.from_pretrained(model_name).to(device)
    
    return model


def safe_empty_cuda_cache():
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.empty_cache()
    except RuntimeError as err:
        if "illegal memory access" in str(err).lower():
            print("[WARN] CUDA empty_cache failed due to illegal memory access. Continuing without clearing cache.")
        else:
            raise


def is_illegal_mem_error(err: Exception) -> bool:
    return isinstance(err, RuntimeError) and "illegal memory access" in str(err).lower()


FORCE_CPU_LIST = {"3816"}
INTERP_ITER_MAX = max(0, int(os.environ.get("HW4_INTERP_ITER_MAX", "6")))
INTERP_MIN_SELECTED = max(0, int(os.environ.get("HW4_INTERP_MIN_SELECTED", "1")))
INTERP_GAP_THRESHOLD = float(os.environ.get("HW4_INTERP_GAP_THRESHOLD", "0.18"))
INTERP_POS_JUMP_MAX = float(os.environ.get("HW4_INTERP_POS_JUMP_MAX", "0.18"))
INTERP_PIXEL_JUMP_MAX = float(os.environ.get("HW4_INTERP_PIXEL_JUMP_MAX", "0.22"))
INTERP_CONF_THRESHOLD = float(os.environ.get("HW4_INTERP_CONF_THRESHOLD", "0.55"))
INTERP_MEDIUM_CONF_THRESHOLD = float(os.environ.get("HW4_INTERP_MEDIUM_CONF_THRESHOLD", "0.6"))
INTERP_MEDIUM_FRAME_COUNT = max(0, int(os.environ.get("HW4_INTERP_MEDIUM_FRAME_COUNT", "5")))
INTERP_PAIRWISE_CHAIN = os.environ.get("HW4_INTERP_PAIRWISE_CHAIN", "0") != "0"
INTERP_HEAVY_CONF_THRESHOLD = float(os.environ.get("HW4_INTERP_HEAVY_CONF_THRESHOLD", "0.4"))
INTERP_HEAVY_ITER_MAX = max(0, int(os.environ.get("HW4_INTERP_HEAVY_ITER_MAX", "6")))
INTERP_HEAVY_ALIGN_MULT = max(1.0, float(os.environ.get("HW4_INTERP_HEAVY_ALIGN_MULT", "2.0")))
INTERP_COMBO_CONF_THRESHOLD = float(os.environ.get("HW4_INTERP_COMBO_CONF_THRESHOLD", "0.6"))
INTERP_COMBO_MIN_FRAMES = max(0, int(os.environ.get("HW4_INTERP_COMBO_MIN_FRAMES", "3")))
INTERP_COMBO_MAX_FRAMES = max(INTERP_COMBO_MIN_FRAMES, int(os.environ.get("HW4_INTERP_COMBO_MAX_FRAMES", "6")))
INTERP_COMBO_MAX_VARIANTS = max(1, int(os.environ.get("HW4_INTERP_COMBO_MAX_VARIANTS", "10")))
INTERP_MULTI_CONF_MARGIN = float(os.environ.get("HW4_INTERP_MULTI_CONF_MARGIN", "0.1"))


class ImageCache:
    """
    Per-sample helper that loads & normalizes each image once and
    returns shallow copies with updated indices when a sequence is built.
    """

    def __init__(self, image_size: int):
        self.image_size = image_size
        self._cache: Dict[str, Dict] = {}

    def _load_entry(self, path: str) -> Dict:
        loaded = load_images([path], size=self.image_size, verbose=False)
        if not loaded:
            raise ValueError(f"Failed to load image for cache: {path}")
        entry = dict(loaded[0])
        # idx/instance will be overridden per sequence, so drop them.
        entry.pop("idx", None)
        entry.pop("instance", None)
        self._cache[path] = entry
        return entry

    def _get_entry(self, path: str) -> Dict:
        return self._cache.get(path) or self._load_entry(path)

    def build_sequence(self, image_paths: Sequence[str]) -> List[Dict]:
        sequence: List[Dict] = []
        for idx, path in enumerate(image_paths):
            base_entry = dict(self._get_entry(path))
            base_entry["idx"] = idx
            base_entry["instance"] = str(idx)
            sequence.append(base_entry)
        return sequence


def _estimate_sharpness_score(path: str) -> float:
    try:
        with Image.open(path) as img:
            img = img.convert("L").resize((64, 64))
            arr = np.asarray(img, dtype=np.float32)
    except Exception:
        return 0.0
    return float(arr.var())


def _load_gray_image(path: str):
    try:
        with Image.open(path) as img:
            return np.asarray(img.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
    except Exception:
        return None


def _estimate_frame_difference(path_a: str, path_b: str):
    if not path_a or not path_b:
        return None
    img_a = _load_gray_image(path_a)
    img_b = _load_gray_image(path_b)
    if img_a is None or img_b is None:
        return None
    diff = img_a - img_b
    return float(np.sqrt(np.mean(diff * diff)))


def _estimate_frame_position(img1_path: str, img2_path: str, frame_path: str) -> float:
    """Estimate relative position of frame between img1 and img2 using grayscale L2."""
    base1 = _load_gray_image(img1_path)
    base2 = _load_gray_image(img2_path)
    frame = _load_gray_image(frame_path)
    if base1 is None or base2 is None or frame is None:
        return 0.5
    d1 = float(np.linalg.norm(frame - base1))
    d2 = float(np.linalg.norm(frame - base2))
    denom = d1 + d2
    if denom <= 1e-6:
        return 0.5
    return max(0.0, min(1.0, d1 / denom))


def _pick_evenly_spaced_frames(frames, max_num):
    """
    Select at most max_num frames evenly spaced by their 'order' field.
    """
    if not frames or max_num <= 0:
        return []
    frames_sorted = sorted(frames, key=lambda x: x.get("order", 0))
    n = len(frames_sorted)
    if n <= max_num:
        return frames_sorted
    idxs = np.linspace(0, n - 1, max_num, dtype=int)
    return [frames_sorted[i] for i in idxs]


def _pick_sharpest_window_frames(frames, window_count=2):
    """
    Split frames by order into `window_count` contiguous windows and
    keep the sharpest frame from each window.
    """
    if not frames or window_count <= 0:
        return []
    frames_sorted = sorted(frames, key=lambda x: x.get("order", 0))
    windows = []
    n = len(frames_sorted)
    if window_count >= n:
        return frames_sorted
    size = n // window_count
    remainder = n % window_count
    start = 0
    for w in range(window_count):
        extra = 1 if w < remainder else 0
        end = start + size + extra
        windows.append(frames_sorted[start:end])
        start = end
    selected = []
    for window in windows:
        if not window:
            continue
        best = max(window, key=lambda x: x.get("score", 0.0))
        selected.append(best)
    return selected


def _filter_candidate_jumps(frames, max_pos_jump, max_pixel_jump):
    if (max_pos_jump <= 0 and max_pixel_jump <= 0) or not frames:
        return frames
    frames_sorted = sorted(frames, key=lambda x: x.get("order", 0))
    filtered = []
    last_kept = None
    for frame in frames_sorted:
        path = frame.get("path")
        if not path:
            continue
        if last_kept is None:
            filtered.append(frame)
            last_kept = frame
            continue
        last_pos = last_kept.get("pos", 0.5)
        pos = frame.get("pos", 0.5)
        pos_gap = abs(pos - last_pos)
        if max_pos_jump > 0 and pos_gap > max_pos_jump:
            continue
        pixel_gap = None
        if max_pixel_jump > 0:
            pixel_gap = _estimate_frame_difference(last_kept.get("path"), path)
            if pixel_gap is not None and pixel_gap > max_pixel_jump:
                continue
        frame["pos_gap_prev"] = pos_gap
        frame["pixel_gap_prev"] = pixel_gap
        filtered.append(frame)
        last_kept = frame
    return filtered if filtered else frames_sorted


def _enforce_position_gap(selected_frames, candidate_frames, gap_threshold):
    if gap_threshold <= 0 or not candidate_frames:
        return selected_frames
    selected = list(selected_frames)
    candidate_by_path = {f.get("path"): f for f in candidate_frames if f.get("path")}
    selected_paths = {f.get("path") for f in selected if f.get("path")}

    def _frame_pos(frame):
        return frame.get("pos", 0.5)

    added = True
    while added:
        added = False
        sorted_selected = sorted(selected, key=_frame_pos)
        anchors = [(0.0, None)]
        anchors.extend([( _frame_pos(f), f) for f in sorted_selected])
        anchors.append((1.0, None))
        new_frame = None
        best_gap = 0.0
        best_score = None
        for (start_pos, _), (end_pos, _) in zip(anchors[:-1], anchors[1:]):
            gap = end_pos - start_pos
            if gap <= gap_threshold:
                continue
            midpoint = (start_pos + end_pos) / 2.0
            candidates = []
            for frame in candidate_frames:
                path = frame.get("path")
                if not path or path in selected_paths:
                    continue
                pos = frame.get("pos", 0.5)
                if pos <= start_pos or pos >= end_pos:
                    continue
                candidates.append(frame)
            if not candidates:
                continue
            best_local = min(
                candidates,
                key=lambda f: (
                    abs(f.get("pos", 0.5) - midpoint),
                    -f.get("score", 0.0),
                ),
            )
            if best_local is None:
                continue
            local_score = best_local.get("score", 0.0)
            if new_frame is None or gap > best_gap or (
                abs(gap - best_gap) <= 1e-6 and local_score > best_score
            ):
                new_frame = best_local
                best_gap = gap
                best_score = local_score
        if new_frame is not None:
            selected.append(new_frame)
            path = new_frame.get("path")
            if path:
                selected_paths.add(path)
            added = True
    return sorted(selected, key=lambda f: f.get("pos", 0.5))


def _select_chain_mid_frames(frames, max_frames=1):
    if not frames or max_frames <= 0:
        return []
    frames_sorted = sorted(frames, key=lambda x: abs(x.get("pos", 0.5) - 0.5))
    return frames_sorted[:max_frames]


def _generate_combo_sequences(frames, min_frames, max_frames, max_variants):
    if not frames or max_frames <= 0 or max_variants <= 0:
        return []
    frames_sorted = sorted(frames, key=lambda x: x.get("order", 0))
    frames_sorted = [f for f in frames_sorted if f.get("path")]
    if not frames_sorted:
        return []
    combos = []
    seen = set()

    def _add_combo(label, subset):
        key = tuple(f.get("path") for f in subset)
        if not subset or key in seen:
            return
        seen.add(key)
        combos.append((label, subset))

    n = len(frames_sorted)
    for count in range(min_frames, max_frames + 1):
        count = max(1, min(count, n))
        even_subset = _pick_evenly_spaced_frames(frames_sorted, count)
        _add_combo(f"combo_even_{count}", even_subset)

    for count in range(min_frames, max_frames + 1):
        count = max(1, min(count, n))
        if count >= n:
            continue
        for start in range(0, n - count + 1):
            subset = frames_sorted[start:start + count]
            _add_combo(f"combo_window_{count}_{start}", subset)
            if len(combos) >= max_variants:
                return combos

    for idx, frame in enumerate(frames_sorted):
        subset = [frame]
        _add_combo(f"combo_single_{idx}", subset)
        if len(combos) >= max_variants:
            break

    if len(combos) > max_variants:
        combos = combos[:max_variants]
    return combos


def _compute_scene_confidence(scene):
    try:
        conf_list = scene.get_conf()
    except Exception:
        return None
    if not conf_list:
        return None
    values = []
    for conf in conf_list:
        if conf is None:
            continue
        if torch.is_tensor(conf):
            if conf.numel() == 0:
                continue
            values.append(float(conf.detach().mean().item()))
        else:
            arr = np.asarray(conf)
            if arr.size == 0:
                continue
            values.append(float(arr.mean()))
    if not values:
        return None
    return float(np.mean(values))


def prepare_pose_tensors(pred_extrinsic_np, gt_c2w_se3_pair, device):
    pred_extrinsic = torch.from_numpy(pred_extrinsic_np).to(device)
    pred_c2w_pair = pred_extrinsic[[0, -1]]
    if gt_c2w_se3_pair is None:
        gt_c2w_se3_pair = torch.full((2, 3, 4), float('nan'), device=device, dtype=pred_extrinsic.dtype)
    else:
        gt_c2w_se3_pair = gt_c2w_se3_pair.to(device)
    add_row_gt = torch.tensor([0, 0, 0, 1], device=device, dtype=gt_c2w_se3_pair.dtype).expand(2, 1, 4)
    gt_c2w_4x4_pair = torch.cat((gt_c2w_se3_pair, add_row_gt), dim=1)
    return pred_extrinsic, pred_c2w_pair, gt_c2w_4x4_pair


def run_sequence_once(model, sample, device, args, image_paths, align_override=None, image_cache: Optional[ImageCache] = None):
    preloaded_images = None
    if image_cache is not None:
        preloaded_images = image_cache.build_sequence(image_paths)
    pred_extrinsic_np, gt_pose, alignment_performed, scene_conf = inference_one_scene(
        model, sample, device, args, image_paths, align_override=align_override, preloaded_images=preloaded_images
    )
    pred_extrinsic, pred_pair, gt_pair = prepare_pose_tensors(pred_extrinsic_np, gt_pose, device)
    r_err, t_err = calculate_relative_error_c2w_inputs(pred_pair, gt_pair)
    return {
        "pred_extrinsic": pred_extrinsic,
        "pred_pair": pred_pair,
        "gt_pair": gt_pair,
        "alignment_performed": alignment_performed,
        "r_err": float(r_err.item()) if torch.is_tensor(r_err) else float(r_err),
        "t_err": float(t_err.item()) if torch.is_tensor(t_err) else float(t_err),
        "sequence_paths": list(image_paths),
        "num_interp_used": max(0, len(image_paths) - 2),
        "confidence": scene_conf,
    }


def run_pairwise_chain_sequence(
    model,
    sample,
    device,
    args,
    image_paths,
    debug_info=None,
    align_override=None,
    image_cache: Optional[ImageCache] = None,
):
    """
    Run DUSt3R on consecutive pairs and compose the relative transforms.
    """
    if len(image_paths) < 2:
        raise ValueError("Need at least two images for pairwise chain.")

    scene_name = sample['scene_name']
    gt_pose = read_gt_dict(sample['gt'])
    total_transform = np.eye(4, dtype=np.float64)
    segment_debug = []

    segment_confidences = []
    for start_path, end_path in zip(image_paths[:-1], image_paths[1:]):
        pair_paths = [start_path, end_path]
        preloaded = image_cache.build_sequence(pair_paths) if image_cache is not None else None
        pred_extrinsic_np, _, _, seg_conf = inference_one_scene(
            model, sample, device, args, pair_paths, align_override=align_override, preloaded_images=preloaded
        )
        inv_first = closed_form_inverse_se3(pred_extrinsic_np[:1])[0]
        relative = pred_extrinsic_np[1] @ inv_first
        total_transform = relative @ total_transform
        segment_debug.append({
            "paths": pair_paths,
            "relative": relative.tolist(),
            "confidence": seg_conf,
        })
        if seg_conf is not None:
            segment_confidences.append(seg_conf)

    pred_chain = np.stack([np.eye(4, dtype=np.float64), total_transform], axis=0)
    pred_extrinsic, pred_pair, gt_pair = prepare_pose_tensors(pred_chain, gt_pose, device)
    r_err, t_err = calculate_relative_error_c2w_inputs(pred_pair, gt_pair)
    if debug_info is not None:
        debug_info["pairwise_segments"] = segment_debug

    return {
        "pred_extrinsic": pred_extrinsic,
        "pred_pair": pred_pair,
        "gt_pair": gt_pair,
        "alignment_performed": False,
        "r_err": float(r_err.item()) if torch.is_tensor(r_err) else float(r_err),
        "t_err": float(t_err.item()) if torch.is_tensor(t_err) else float(t_err),
        "sequence_paths": list(image_paths),
        "num_interp_used": max(0, len(image_paths) - 2),
        "confidence": float(min(segment_confidences)) if segment_confidences else None,
    }


def select_best_sequence(sample, model, device, args):
    base_paths = sample.get("base_image_paths") or sample["image_paths"]
    candidate_frames = list(sample.get("candidate_frames", []))
    stage_results = []
    debug_info = {
        "base_paths": list(base_paths),
        "candidate_frames": candidate_frames,
        "interp_iter_max": INTERP_ITER_MAX,
        "interp_min_selected": INTERP_MIN_SELECTED,
        "selection_strategy": "sharpest_windows",
        "gap_threshold": INTERP_GAP_THRESHOLD,
        "pos_jump_threshold": INTERP_POS_JUMP_MAX,
        "pixel_jump_threshold": INTERP_PIXEL_JUMP_MAX,
        "initial_paths": list(base_paths),
        "stage_runs": [],
        "combo_params": {
            "conf_threshold": INTERP_COMBO_CONF_THRESHOLD,
            "min_frames": INTERP_COMBO_MIN_FRAMES,
            "max_frames": INTERP_COMBO_MAX_FRAMES,
            "max_variants": INTERP_COMBO_MAX_VARIANTS,
        },
    }

    def _record_stage(name, paths, result, use_chain=False, align_override=None):
        stage_entry = {
            "name": name,
            "paths": list(paths),
            "use_chain": use_chain,
            "align_override": align_override,
            "confidence": result.get("confidence"),
        }
        debug_info["stage_runs"].append(stage_entry)

    def _run_stage(name, paths, use_chain=False, align_override=None):
        if use_chain:
            res = run_pairwise_chain_sequence(
                model, sample, device, args, paths, debug_info, align_override=align_override
            )
        else:
            res = run_sequence_once(
                model, sample, device, args, paths, align_override=align_override
            )
        _record_stage(name, paths, res, use_chain=use_chain, align_override=align_override)
        stage_results.append({
            "name": name,
            "paths": list(paths),
            "result": res,
        })
        return res

    def _conf_value(res):
        conf = res.get("confidence")
        return conf if conf is not None else float("-inf")

    def _paths_from_frames(frames):
        return [base_paths[0]] + [f["path"] for f in frames] + [base_paths[-1]] if frames else list(base_paths)

    def _refine_sequences(frames, label, max_variants=3):
        results = []
        if not frames or len(frames) <= 1:
            return results
        variants = []
        for idx in range(len(frames)):
            variant = [f for j, f in enumerate(frames) if j != idx]
            if not variant:
                continue
            variants.append((f"{label}_drop{idx}", variant))
            if len(variants) >= max_variants:
                break
        mid = len(frames) // 2
        first_half = frames[:max(1, mid)]
        second_half = frames[mid:]
        if first_half:
            variants.append((f"{label}_firsthalf", first_half))
        if second_half:
            variants.append((f"{label}_secondhalf", second_half))
        seen = set()
        dedup_variants = []
        for name, subset in variants:
            key = tuple(f.get("path") for f in subset)
            if key in seen:
                continue
            seen.add(key)
            dedup_variants.append((name, subset))
        for name, subset in dedup_variants:
            paths = _paths_from_frames(subset)
            if len(paths) <= 2:
                continue
            results.append((name, subset, paths))
        return results

    best_result = None
    best_conf = float("-inf")

    base_result = _run_stage("endpoints", base_paths, use_chain=False)
    debug_info["initial_confidence"] = base_result.get("confidence")
    best_result = base_result
    best_conf = _conf_value(base_result)
    bridge_frames = []
    sequence_paths = list(base_paths)
    run_paths = list(base_paths)
    bridge_frames = []
    sequence_paths = list(base_paths)

    def _prepare_bridge_frames(window_cnt):
        if not (candidate_frames and INTERP_ITER_MAX > 0):
            return [], list(base_paths)
        frames = _pick_sharpest_window_frames(candidate_frames, window_count=window_cnt)
        if INTERP_MIN_SELECTED > 0 and len(frames) < INTERP_MIN_SELECTED:
            extra_needed = max(0, min(len(candidate_frames), INTERP_MIN_SELECTED) - len(frames))
            remaining = [f for f in candidate_frames if f not in frames]
            remaining_sorted = sorted(remaining, key=lambda x: x.get("score", 0.0), reverse=True)
            frames.extend(remaining_sorted[:extra_needed])
        frames = list({f["path"]: f for f in frames if f.get("path")}.values())
        frames = _enforce_position_gap(frames, candidate_frames, INTERP_GAP_THRESHOLD)
        frames = sorted(frames, key=lambda x: x.get("order", 0))
        paths = [base_paths[0]] + [f["path"] for f in frames] + [base_paths[-1]] if frames else list(base_paths)
        return frames, paths

    bridge_frames, sequence_paths = _prepare_bridge_frames(window_cnt=5)
    debug_info["selected_frames"] = bridge_frames
    debug_info["sequence_paths"] = list(sequence_paths)
    debug_info["requested_bridge_count"] = len(bridge_frames)

    run_paths = list(sequence_paths)
    use_chain = INTERP_PAIRWISE_CHAIN and len(sequence_paths) > 2
    if use_chain and bridge_frames:
        chain_frames = _select_chain_mid_frames(bridge_frames, max_frames=1)
        if chain_frames:
            run_paths = [base_paths[0]] + [f["path"] for f in chain_frames] + [base_paths[-1]]
            debug_info["chain_sequence_paths"] = list(run_paths)
        else:
            run_paths = list(base_paths)
    debug_info["run_sequence_paths"] = list(run_paths)

    if len(run_paths) > 2:
        bridge_result = _run_stage(
            "bridged_chain" if use_chain else "bridged_sequence",
            run_paths,
            use_chain=use_chain,
        )
        bridge_conf = _conf_value(bridge_result)
        if bridge_conf > best_conf:
            best_conf = bridge_conf
            best_result = bridge_result
        if bridge_frames and best_conf < INTERP_MEDIUM_CONF_THRESHOLD:
            refinements = _refine_sequences(bridge_frames, "bridge_refine")
            for ref_name, ref_frames, ref_paths in refinements:
                refine_result = _run_stage(
                    ref_name,
                    ref_paths,
                    use_chain=False,
                )
                refine_conf = _conf_value(refine_result)
                if refine_conf > best_conf:
                    best_conf = refine_conf
                    best_result = refine_result
    else:
        debug_info["chain_sequence_paths"] = list(base_paths)

    medium_result = None
    medium_paths = None
    if candidate_frames:
        medium_count = min(
            len(candidate_frames),
            max(INTERP_MEDIUM_FRAME_COUNT, len(bridge_frames) + 2, INTERP_MIN_SELECTED + 1),
        )
        medium_frames = _pick_evenly_spaced_frames(candidate_frames, medium_count)
        medium_frames = list({f["path"]: f for f in medium_frames if f.get("path")}.values())
        medium_frames = _enforce_position_gap(medium_frames, candidate_frames, INTERP_GAP_THRESHOLD)
        medium_frames = sorted(medium_frames, key=lambda x: x.get("order", 0))
        medium_paths = [base_paths[0]] + [f["path"] for f in medium_frames] + [base_paths[-1]] if medium_frames else list(base_paths)
        if len(medium_paths) > 2:
            debug_info["medium_selected_frames"] = medium_frames
            debug_info["medium_sequence_paths"] = list(medium_paths)
            medium_result = _run_stage(
                "medium_sequence",
                medium_paths,
                use_chain=False,
                align_override=None,
            )
            medium_conf = _conf_value(medium_result)
            if medium_conf > best_conf:
                best_conf = medium_conf
                best_result = medium_result

    heavy_result = None
    heavy_paths = None
    if candidate_frames and best_conf < INTERP_HEAVY_CONF_THRESHOLD:
        heavy_count = min(
            len(candidate_frames),
            max(INTERP_HEAVY_ITER_MAX, len(bridge_frames) + 2, INTERP_MIN_SELECTED + 2),
        )
        heavy_frames = _pick_evenly_spaced_frames(candidate_frames, heavy_count)
        heavy_frames = list({f["path"]: f for f in heavy_frames if f.get("path")}.values())
        heavy_frames = _enforce_position_gap(heavy_frames, candidate_frames, INTERP_GAP_THRESHOLD)
        heavy_frames = sorted(heavy_frames, key=lambda x: x.get("order", 0))
        heavy_paths = [base_paths[0]] + [f["path"] for f in heavy_frames] + [base_paths[-1]] if heavy_frames else list(base_paths)
        if len(heavy_paths) > 2:
            debug_info["heavy_selected_frames"] = heavy_frames
            debug_info["heavy_sequence_paths"] = list(heavy_paths)
            heavy_align = int(args.dust3r_align_niter * INTERP_HEAVY_ALIGN_MULT)
            heavy_result = _run_stage(
                "heavy_sequence",
                heavy_paths,
                use_chain=False,
                align_override=heavy_align,
            )
            heavy_conf = _conf_value(heavy_result)
            if heavy_conf > best_conf:
                best_conf = heavy_conf
                best_result = heavy_result

    combo_result = None
    if candidate_frames and best_conf < INTERP_COMBO_CONF_THRESHOLD:
        combo_variants = _generate_combo_sequences(
            candidate_frames,
            INTERP_COMBO_MIN_FRAMES,
            INTERP_COMBO_MAX_FRAMES,
            INTERP_COMBO_MAX_VARIANTS,
        )
        for combo_name, combo_frames in combo_variants:
            combo_paths = _paths_from_frames(combo_frames)
            if len(combo_paths) <= 2:
                continue
            combo_result = _run_stage(
                combo_name,
                combo_paths,
                use_chain=False,
                align_override=None,
            )
            combo_conf = _conf_value(combo_result)
            if combo_conf > best_conf:
                best_conf = combo_conf
                best_result = combo_result

    base_conf_val = _conf_value(base_result)
    best_final_conf = _conf_value(best_result)
    multi_candidate = None
    multi_conf = float("-inf")
    for entry in stage_results:
        conf = _conf_value(entry["result"])
        if conf == float("-inf"):
            continue
        if len(entry["paths"]) <= 2:
            continue
        if conf > multi_conf:
            multi_candidate = entry
            multi_conf = conf
    if multi_candidate is not None:
        if (best_result is base_result and
                multi_conf >= base_conf_val - INTERP_MULTI_CONF_MARGIN):
            best_result = multi_candidate["result"]
            best_final_conf = multi_conf
        elif multi_conf >= best_final_conf - INTERP_MULTI_CONF_MARGIN:
            best_result = multi_candidate["result"]
            best_final_conf = multi_conf

    final_stage = None
    for entry in stage_results:
        if entry["result"] is best_result:
            final_stage = entry["name"]
            break
    debug_info["selected_stage"] = final_stage
    debug_info["final_confidence"] = best_result.get("confidence")
    best_result["interp_debug"] = debug_info
    return best_result

def resolve_interpolated_scene(interpolated_dir, idx_key_str):
    """
    Finds the directory containing interpolated frames for a given sample index.
    """
    if not interpolated_dir:
        raise ValueError("Interpolated directory is not provided.")

    candidates = [
        os.path.join(interpolated_dir, idx_key_str, 'dynamicrafter'),
        os.path.join(interpolated_dir, 'results_wide_baseline', idx_key_str, 'dynamicrafter')
    ]

    for cand in candidates:
        if os.path.isdir(cand):
            return cand

    # Try pattern matching to handle folders like dynamicrafter_*_seedXXXX/idx/dynamicrafter
    patterns = [
        os.path.join(interpolated_dir, '*', idx_key_str, 'dynamicrafter'),
        os.path.join(interpolated_dir, '*', '*', idx_key_str, 'dynamicrafter'),
    ]
    for pattern in patterns:
        matches = glob.glob(pattern)
    if matches:
        return matches[0]

    recursive_pattern = os.path.join(interpolated_dir, '**', idx_key_str, 'dynamicrafter')
    matches = glob.glob(recursive_pattern, recursive=True)
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Interpolated dir not found for idx {idx_key_str}: base {interpolated_dir}")


def write_scene_debug_json(output_dir, subfolder, scene_idx, status, rotation_matrix):
    if not output_dir:
        return
    target_dir = os.path.join(output_dir, subfolder)
    os.makedirs(target_dir, exist_ok=True)
    payload = {
        "id": scene_idx,
        "status": status,
        "R_pred": rotation_matrix
    }
    json_path = os.path.join(target_dir, f"{scene_idx}.json")
    with open(json_path, "w") as f:
        json.dump(payload, f)


def write_interpolation_debug_json(output_dir, subfolder, scene_idx, debug_info):
    if not output_dir or not debug_info:
        return
    target_dir = os.path.join(output_dir, subfolder)
    os.makedirs(target_dir, exist_ok=True)

    def _serialize_frames(frames):
        serialized = []
        for frame in frames or []:
            if not isinstance(frame, dict):
                continue
            serialized.append({
                "path": frame.get("path"),
                "order": frame.get("order"),
                "score": frame.get("score"),
                "pos": frame.get("pos"),
            })
        return serialized

    payload = {
        "id": scene_idx,
        "base_paths": debug_info.get("base_paths", []),
        "sequence_paths": debug_info.get("sequence_paths", []),
        "run_sequence_paths": debug_info.get("run_sequence_paths", []),
        "chain_sequence_paths": debug_info.get("chain_sequence_paths"),
        "candidate_frames": _serialize_frames(debug_info.get("candidate_frames")),
        "selected_frames": _serialize_frames(debug_info.get("selected_frames")),
        "interp_iter_max": debug_info.get("interp_iter_max"),
        "interp_min_selected": debug_info.get("interp_min_selected"),
        "requested_bridge_count": debug_info.get("requested_bridge_count"),
        "gap_threshold": debug_info.get("gap_threshold"),
        "pos_jump_threshold": debug_info.get("pos_jump_threshold"),
        "pixel_jump_threshold": debug_info.get("pixel_jump_threshold"),
        "initial_paths": debug_info.get("initial_paths"),
        "initial_confidence": debug_info.get("initial_confidence"),
        "final_confidence": debug_info.get("final_confidence"),
        "stage_runs": debug_info.get("stage_runs"),
        "heavy_sequence_paths": debug_info.get("heavy_sequence_paths"),
        "heavy_selected_frames": _serialize_frames(debug_info.get("heavy_selected_frames")),
        "medium_sequence_paths": debug_info.get("medium_sequence_paths"),
        "medium_selected_frames": _serialize_frames(debug_info.get("medium_selected_frames")),
        "combo_params": debug_info.get("combo_params"),
    }
    json_path = os.path.join(target_dir, f"{scene_idx}.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)


def load_samples_from_files(index_txt_path, gt_npy_path, data_root, interpolated_dir, use_original_endpoints, test_only=False):
    """
    Loads sample info. Returns a list of dicts. Each dict contains:
    'scene_name': str
    'image_paths': list[str] (list of image file paths to load)
    'gt': dict (ground truth data, or None)
    """
    samples = []
    gt_data_dict = {}  # Initialize as empty dict

    # 1. Load Ground Truth Data (only if not in test_only mode)
    if not test_only:
        print(f"Loading Ground Truth from: {gt_npy_path}")
        if not gt_npy_path or not os.path.exists(gt_npy_path):
             raise FileNotFoundError(f"GT .npy file not found: {gt_npy_path}. (Use --test_only if no GT is available)")
        try:
            gt_data_dict = np.load(gt_npy_path, allow_pickle=True).item()
            print(f"Loaded {len(gt_data_dict)} GT entries.")
        except Exception as e: raise IOError(f"Could not load or parse .npy file: {e}")
    else:
        print("Running in --test_only mode. Ground truth will not be loaded.")


    # 2. Parse the Index TXT File
    print(f"Loading samples from: {index_txt_path}")
    if not os.path.exists(index_txt_path): raise FileNotFoundError(f"Index .txt file not found: {index_txt_path}")

    with open(index_txt_path, 'r') as f: lines = f.readlines()
    data_started = False
    for line in lines:
        line = line.strip()
        if not line: continue
        if line.startswith('idx img1 img2'): data_started = True; continue
        if not data_started or line.startswith('---'): continue

        parts = line.split()
        if len(parts) >= 3:
            idx_key_str = parts[0]
            try:
                # --- THIS IS THE CORRECT LOGIC ---
                idx_key_int = int(idx_key_str)
                
                # Get GT data. This will be None if:
                # 1. test_only=True (because gt_data_dict is empty)
                # 2. test_only=False and the key is missing from the loaded dict
                gt_data_for_sample = gt_data_dict.get(idx_key_int)
                
                # Only warn if we *expected* GT but didn't find it.
                if not test_only and gt_data_for_sample is None:
                    print(f"Warning: idx {idx_key_str} from .txt not found in .npy GT. Proceeding without GT for this sample.")

                # --- The 'continue' is GONE. We now load images for EVERY sample. ---

                image_paths = [] # List of paths for this sample
                original_img1_rel_path = parts[1]
                original_img2_rel_path = parts[2]

                # --- Determine list of image paths ---
                base_image_paths = []
                candidate_frames = []
                if use_original_endpoints:
                    if not data_root or not interpolated_dir:
                        raise ValueError("--use_original_endpoints requires both --data_root and --interpolated_dir")
                    img1_path = os.path.join(data_root, original_img1_rel_path)
                    img2_path = os.path.join(data_root, original_img2_rel_path)
                    if not os.path.exists(img1_path) or not os.path.exists(img2_path):
                        raise FileNotFoundError(f"Original endpoint image not found: {img1_path} or {img2_path}")

                    scene_img_dir = resolve_interpolated_scene(interpolated_dir, idx_key_str)
                    all_pngs = glob.glob(os.path.join(scene_img_dir, "*.png"))

                    def get_frame_num(p):
                        try:
                            return int(os.path.basename(p).split('frame')[-1].split('.')[0])
                        except:
                            return -1

                    sorted_pngs = sorted(all_pngs, key=get_frame_num)

                    if len(sorted_pngs) < 3:
                        raise ValueError(f"Expected >= 3 frames in {scene_img_dir}, found {len(sorted_pngs)}")
                    interpolated_middle_frames = sorted_pngs[1:-1]
                    for order_idx, frame_path in enumerate(interpolated_middle_frames):
                        score = _estimate_sharpness_score(frame_path)
                        pos = _estimate_frame_position(img1_path, img2_path, frame_path)
                        candidate_frames.append({
                            "path": frame_path,
                            "score": score,
                            "order": order_idx,
                            "pos": pos
                        })
                    candidate_frames = _filter_candidate_jumps(
                        candidate_frames,
                        INTERP_POS_JUMP_MAX,
                        INTERP_PIXEL_JUMP_MAX
                    )
                    base_image_paths = [img1_path, img2_path]
                    image_paths = list(base_image_paths)
                    print(f"[DEBUG] Sample {idx_key_str}: scored {len(candidate_frames)} interpolated frames")

                elif interpolated_dir:
                    scene_img_dir = resolve_interpolated_scene(interpolated_dir, idx_key_str)
                    all_pngs = glob.glob(os.path.join(scene_img_dir, "*.png"))

                    def get_frame_num(p):
                        try:
                            return int(os.path.basename(p).split('frame')[-1].split('.')[0])
                        except:
                            return -1

                    sorted_pngs = sorted(all_pngs, key=get_frame_num)
                    if len(sorted_pngs) < 2:
                        raise ValueError(f"Expected >= 2 frames in {scene_img_dir}")
                    image_paths = sorted_pngs
                    base_image_paths = [sorted_pngs[0], sorted_pngs[-1]]

                elif data_root:
                    img1_path = os.path.join(data_root, original_img1_rel_path)
                    img2_path = os.path.join(data_root, original_img2_rel_path)
                    if not os.path.exists(img1_path) or not os.path.exists(img2_path):
                        raise FileNotFoundError(f"Original image not found: {img1_path} or {img2_path}")
                    image_paths = [img1_path, img2_path]
                    base_image_paths = list(image_paths)
                else:
                    raise ValueError("Logic error: No valid image source configuration.")

                samples.append({
                    'scene_name': idx_key_str,
                    'image_paths': image_paths,
                    'base_image_paths': base_image_paths if base_image_paths else list(image_paths),
                    'candidate_frames': candidate_frames,
                    'gt': gt_data_for_sample
                })
                # --- END CORRECT LOGIC ---

            except (ValueError, FileNotFoundError, Exception) as e:
                # Catch errors during path construction or existence check for one line
                print(f"Warning: Error processing line for idx '{idx_key_str}': {e}. Skipping sample.")

    print(f"Loaded {len(samples)} valid samples to process.")
    if len(samples) == 0:
        raise ValueError("No valid samples loaded. Check file paths and content.")
    return samples


def read_gt_dict(gt_raw):
    if gt_raw is None:
        return None
    # --- Extract GT Rotations (C2W) ---
    gt_c2w_rot1 = get_c2w_rotation_from_gt_dict(gt_raw['img1']) 
    gt_c2w_rot2 = get_c2w_rotation_from_gt_dict(gt_raw['img2']) 
   
    gt_c2w_rot_pair = np.stack([gt_c2w_rot1, gt_c2w_rot2], axis=0) # (2, 3, 3)

    # --- Extract GT Translations (C2W) if possible ---
    gt_c2w_tvec1 = get_c2w_translation_from_gt_dict(gt_raw['img1'], gt_c2w_rot1) 
    gt_c2w_tvec2 = get_c2w_translation_from_gt_dict(gt_raw['img2'], gt_c2w_rot2) 

    # Store as a pair (can contain None if keys were missing)
    gt_c2w_tvec_pair = None
    if gt_c2w_tvec1 is not None and gt_c2w_tvec2 is not None:
        gt_c2w_tvec_pair = np.stack([gt_c2w_tvec1, gt_c2w_tvec2], axis=0) # (2, 3)

    # Convert numpy arrays to tensors for collation
    gt_rot_tensor = torch.from_numpy(gt_c2w_rot_pair).to(torch.float64)   # (2, 3, 3) 
    # Handle potential None for translation
    gt_tvec_tensor = torch.from_numpy(gt_c2w_tvec_pair).to(torch.float64) \
                        if gt_c2w_tvec_pair is not None else torch.full((2, 3), float('nan'))

    
    # --- Store the full 4x4 C2W GT matrix pair ---
    # 1. Reshape tvec from (2, 3) to (2, 3, 1) so it can be concatenated
    gt_tvec_tensor  = gt_tvec_tensor.unsqueeze(-1)
    gt_c2w_se3_pair = torch.cat([gt_rot_tensor, gt_tvec_tensor], dim=2)        

    return gt_c2w_se3_pair



def inference_one_scene(model, sample, device, args, image_paths, align_override=None, preloaded_images: Optional[Sequence[Dict]] = None):
    """
    Performs inference for one scene/sample using Dust3R model.
    sample: dict with keys 'scene_name', 'gt'
    Returns predicted extrinsics as numpy array of shape (S, 4, 4)
    """
    scene_name = sample['scene_name']
    gt_data_raw = sample['gt']

    scene_graph_type = "complete"
    if len(image_paths) > 2:
        scene_graph_type = "swin-1-noncyclic"
    seq_batch = max(1, min(args.batch_size, max(1, len(image_paths) // 2)))
    seq_align = args.dust3r_align_niter
    if len(image_paths) <= 2:
        seq_batch = 1
        seq_align = min(seq_align, max(120, args.dust3r_align_niter // 2))
    else:
        seq_align = max(seq_align, max(400, args.dust3r_align_niter))
    if align_override is not None:
        seq_align = max(10, int(align_override))

    scene, alignment_performed = run_dust3r_scene(
        model=model,
        image_paths=image_paths,
        device=device,
        image_size=args.dust3r_image_size,
        batch_size=seq_batch,
        align_niter=seq_align,
        align_schedule=args.dust3r_align_schedule,
        align_lr=args.dust3r_align_lr,
        verbose=False,
        scene_graph_type=scene_graph_type,
        scene_name=scene_name,
        preloaded_images=preloaded_images,
    )

    scene_conf = _compute_scene_confidence(scene)
    poses_from_scene = scene.get_im_poses()
    poses_np_cpu = [p.detach().cpu().numpy() for p in poses_from_scene]
    expected_num_poses = len(image_paths)
    if len(poses_np_cpu) != expected_num_poses:
        raise ValueError(
            f"Expected {expected_num_poses} poses from DUST3R for {scene_name}, "
            f"but got {len(poses_np_cpu)}."
        )
    pred_extrinsic = np.stack(poses_np_cpu, axis=0)
    gt_pose = read_gt_dict(gt_data_raw)
    return pred_extrinsic, gt_pose, alignment_performed, scene_conf


def main():
    args = parse_args()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available. Falling back to CPU.")
        device = "cpu"
    if device == "cuda" and "CUDA_LAUNCH_BLOCKING" not in os.environ:
        print("[INFO] You can run with CUDA_LAUNCH_BLOCKING=1 to get more accurate CUDA stack traces.")
    if device == "cpu":
        print("[INFO] Running DUSt3R on CPU (fallback mode).")

    set_random_seeds(args.seed)
    model = load_dust3r_model(device, args.model_path)
    active_model = model
    active_device = device
    cpu_fallback_model = None

    def _should_retry_sample_on_cpu(err: Exception) -> bool:
        if is_illegal_mem_error(err):
            return False
        if not isinstance(err, RuntimeError):
            return False
        if not (isinstance(active_device, str) and active_device.startswith("cuda") and torch.cuda.is_available()):
            return False
        return True
    
    samples_to_process = load_samples_from_files(
        args.index_txt_path, args.gt_npy_path, args.data_root, args.interpolated_dir, args.use_original_endpoints, args.test_only
    )


    all_r_errors = []
    all_t_errors = []
    all_predicted_poses = {}
    debug_subdir = "debug_interpolated" if args.interpolated_dir else "debug_original"
    debug_root = args.output_dir or (os.path.dirname(args.save_pose_path) if args.save_pose_path else None)

    for idx, sample in enumerate(tqdm(samples_to_process, desc="Processing Samples")):
        init_im_poses.reset_pnp_failure_flag()
        scene_idx_str = sample['scene_name']
        print(f"[INFO] Processing sample index {idx}: {scene_idx_str}")
        per_sample_device = active_device
        per_sample_model = active_model
        if scene_idx_str in FORCE_CPU_LIST and active_device != "cpu":
            if cpu_fallback_model is None:
                print("[INFO] Preloading DUSt3R model on CPU for forced samples...")
                cpu_fallback_model = load_dust3r_model("cpu", args.model_path)
                cpu_fallback_model.eval()
            per_sample_model = cpu_fallback_model
            per_sample_device = "cpu"
        best_result = None
        while True:
            try:
                best_result = select_best_sequence(sample, per_sample_model, per_sample_device, args)
                break
            except Exception as exc:
                if is_illegal_mem_error(exc):
                    print(f"[WARN] Sample {scene_idx_str} hit CUDA illegal memory access. Skipping this sample.")
                    best_result = None
                    break
                if _should_retry_sample_on_cpu(exc):
                    print(f"[WARN] Sample {scene_idx_str} failed on CUDA with error: {exc}. Retrying on CPU...")
                    safe_empty_cuda_cache()
                    if cpu_fallback_model is None:
                        print("[INFO] Loading DUSt3R model on CPU for fallback execution...")
                        cpu_fallback_model = load_dust3r_model("cpu", args.model_path)
                        cpu_fallback_model.eval()
                    if active_device != "cpu":
                        print("[INFO] Switching all remaining samples to CPU mode.")
                    active_model = cpu_fallback_model
                    active_device = "cpu"
                    per_sample_model = active_model
                    per_sample_device = "cpu"
                    continue
                else:
                    print(f"[WARN] Sample {scene_idx_str} failed with error: {exc}. Skipping.")
                    traceback.print_exc()
                    best_result = None
                    break
        if best_result is None:
            continue

        pred_c2w_pair = best_result["pred_pair"]
        gt_c2w_4x4_pair = best_result["gt_pair"]
        alignment_performed = best_result["alignment_performed"]
        all_predicted_poses[scene_idx_str] = pred_c2w_pair.detach().cpu().numpy()

        all_r_errors.append(best_result["r_err"])
        all_t_errors.append(best_result["t_err"])

        pnp_failed = init_im_poses.consume_pnp_failure_flag()
        status = "pnp_failed" if pnp_failed else "ok"
        rot_matrix = None
        if not pnp_failed:
            rot_matrix = pred_c2w_pair[0, :3, :3].detach().cpu().numpy().tolist()
        if args.save_debug_json:
            write_scene_debug_json(debug_root, debug_subdir, scene_idx_str, status, rot_matrix)
            interp_debug = best_result.get("interp_debug")
            if interp_debug:
                write_interpolation_debug_json(
                    debug_root,
                    f"{debug_subdir}_frames",
                    scene_idx_str,
                    interp_debug,
                )
        needs_alignment = len(best_result["sequence_paths"]) > 2
        if needs_alignment:
            if alignment_performed:
                print(f"[INFO] Global alignment success for sample {scene_idx_str}")
            else:
                print(f"[WARN] Global alignment skipped for sample {scene_idx_str}")
        else:
            print(f"[INFO] Global alignment not required for sample {scene_idx_str}")


    ### --- Save predicted poses dictionary after the loop --- ###
    if args.save_pose_path:
        try:
            # Ensure the output directory exists
            output_dir = os.path.dirname(args.save_pose_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            print(f"\nSaving {len(all_predicted_poses)} predicted poses to {args.save_pose_path}...")
            np.save(args.save_pose_path, all_predicted_poses)
            print("Poses saved successfully.")
        
        except Exception as e:
            print(f"\nWarning: Could not save predicted poses to {args.save_pose_path}. Error: {e}")

    print_summary_report(all_r_errors, all_t_errors, args.eval_mode)
    print(f"\nEvaluation finished. Model: {args.model_path}")


if __name__ == "__main__":
    # (Dependency checks)
    for pkg in ['numpy', 'torch', 'scipy', 'tqdm']: # Added tqdm
        try: __import__(pkg)
        except ImportError: print(f"Error: Dependency '{pkg}' not found."); sys.exit(1)
    args = parse_args()
    main()
