import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from roma import rotmat_geodesic_distance

from args import parse_args
from metrics import print_summary_report
from utils import set_random_seeds

from dust3r_inference import (
    load_dust3r_model,
    load_samples_from_files,
    run_sequence_once,
    write_scene_debug_json,
    write_interpolation_debug_json,
    safe_empty_cuda_cache,
    is_illegal_mem_error,
    ImageCache,
)

MAX_RANDOM_SAMPLES = max(0, int(os.environ.get("HW4_INTERPOSE_RANDOM_SAMPLES", "10")))
BASELINE_ONLY_MODE = os.environ.get("HW4_BASELINE_ONLY_MODE", "0") == "1"


def _run_sequence(model, sample, device, args, image_paths, image_cache: Optional[ImageCache] = None):
    """Thin wrapper so the InterPose-Lite code can reuse the existing runner."""
    return run_sequence_once(model, sample, device, args, image_paths, image_cache=image_cache)


@dataclass
class FrameInfo:
    """Metadata for a single interpolated frame."""

    path: str
    order: int
    pos: float
    score: float

    @classmethod
    def from_raw(cls, raw: Dict) -> "FrameInfo":
        return cls(
            path=raw.get("path", ""),
            order=int(raw.get("order", 0)),
            pos=float(raw.get("pos", 0.5)),
            score=float(raw.get("score", 0.0)),
        )


class DiskInterpolationAdapter:
    """
    Lightweight interpolator wrapper that reuses cached frames on disk.
    It mimics different seeds/directions by jittering the ordering.
    """

    def __init__(self, frames: Sequence[FrameInfo], max_frames: int = 14):
        if not frames:
            raise ValueError("No interpolated frames available for this sample.")
        frames = sorted(frames, key=lambda f: (f.order, f.pos))
        self.frames = list(frames[:max_frames])
        self.max_frames = max_frames

    def generate_sequence(self, head: str, tail: str, seed: int, direction: str = "forward") -> List[str]:
        rng = random.Random(seed)
        frames = list(self.frames)
        if direction == "reverse":
            frames = list(reversed(frames))
        jittered: List[Tuple[float, str]] = []
        for idx, frame in enumerate(frames):
            if not frame.path or not os.path.exists(frame.path):
                continue
            noise = rng.uniform(-0.35, 0.35)
            jittered.append((idx + noise, frame.path))
        jittered.sort(key=lambda x: x[0])
        ordered = [path for _, path in jittered]
        if direction == "reverse":
            # Tail->Head is created via reversal but we always return Head->Tail order.
            ordered = list(reversed(ordered))
        return ordered


def generate_interpolation_variants(head: str, tail: str, interpolator: DiskInterpolationAdapter) -> List[List[str]]:
    """
    Step 1 – produce four interpolation variants by toggling seed/direction.
    Each entry is a list of middle-frame image paths (head/tail excluded).
    """
    return [
        interpolator.generate_sequence(head, tail, seed=0, direction="forward"),
        interpolator.generate_sequence(head, tail, seed=1, direction="forward"),
        interpolator.generate_sequence(head, tail, seed=0, direction="reverse"),
        interpolator.generate_sequence(head, tail, seed=1, direction="reverse"),
    ]


def select_three_middle_frames(interpolated_frames: Sequence[str]) -> List[str]:
    """
    Step 2 – pick exactly three evenly spaced middle frames (never endpoints).
    """
    frames = [p for p in interpolated_frames if p]
    n = len(frames)
    if n <= 3:
        return frames[:3]
    interior_start = 1
    interior_end = max(interior_start, n - 2)
    positions = np.linspace(interior_start, interior_end, num=3)
    indices: List[int] = []
    for pos in positions:
        idx = int(round(pos))
        idx = max(1, min(n - 2, idx))
        indices.append(idx)
    indices = sorted(set(indices))
    while len(indices) < 3 and n - 2 not in indices:
        indices.append(n - 2)
    indices = indices[:3]
    return [frames[i] for i in indices]


def _random_three_frames(frames: Sequence[str], rng: random.Random) -> List[str]:
    valid = [p for p in frames if p]
    if not valid:
        return []
    if len(valid) <= 3:
        return list(valid)
    indices = rng.sample(range(len(valid)), k=3)
    indices.sort()
    return [valid[i] for i in indices]


def sample_poses_for_sequence(
    sequence_frames: Sequence[str],
    head: str,
    tail: str,
    dust3r_model,
    sample: Dict,
    device: str,
    args,
    rng: random.Random,
    uniform_subset: Sequence[str],
    image_cache: Optional[ImageCache],
) -> List[Dict]:
    """
    Step 3 – run DUSt3R sampling for one sequence.
    Returns a list of 11 pose dictionaries (some runs can fail -> fewer outputs).
    """
    sampling_sets = [("uniform", list(uniform_subset))]
    for idx in range(MAX_RANDOM_SAMPLES):
        sampling_sets.append((f"random_{idx+1}", _random_three_frames(sequence_frames, rng)))

    pose_runs: List[Dict] = []
    for label, subset in sampling_sets:
        # Always clamp the interpolated portion to <= 3 frames.
        subset_clamped = [p for p in subset if p][:3]
        image_paths = [head] + subset_clamped + [tail]
        try:
            result = _run_sequence(dust3r_model, sample, device, args, image_paths, image_cache=image_cache)
        except Exception as exc:
            print(f"[WARN] DUSt3R run '{label}' failed for {sample['scene_name']}: {exc}")
            continue
        result["interpose_subset"] = list(subset_clamped)
        result["interpose_label"] = label
        pose_runs.append(result)
    return pose_runs


def _relative_rotation(pose_result: Dict) -> torch.Tensor:
    pair = pose_result["pred_pair"]
    if isinstance(pair, np.ndarray):
        pair = torch.from_numpy(pair)
    rot = pair.detach().cpu()[:, :3, :3]
    return rot[0].transpose(0, 1) @ rot[1]


def compute_medoid_pose(poses: Sequence[Dict]) -> Dict:
    """
    Step 4 – medoid pose based on pairwise geodesic rotation distances.
    """
    if not poses:
        raise ValueError("No poses available to compute medoid.")
    rel_rots = [_relative_rotation(p) for p in poses]
    n = len(rel_rots)
    dist_matrix = torch.zeros((n, n), dtype=torch.float64)
    for i in range(n):
        dist_matrix[i, i] = 0.0
        for j in range(i + 1, n):
            dist = rotmat_geodesic_distance(
                rel_rots[i].unsqueeze(0),
                rel_rots[j].unsqueeze(0),
            )
            value = float(dist.item())
            dist_matrix[i, j] = value
            dist_matrix[j, i] = value
    total_d = dist_matrix.sum(dim=1)
    medoid_idx = int(torch.argmin(total_d).item())
    medoid_pose = poses[medoid_idx]
    medoid_pose["medoid_index"] = medoid_idx
    medoid_pose["medoid_distances"] = dist_matrix[medoid_idx].tolist()
    return medoid_pose


def pose_rotation_distance(pose_a: Dict, pose_b: Dict) -> float:
    rel_a = _relative_rotation(pose_a)
    rel_b = _relative_rotation(pose_b)
    dist = rotmat_geodesic_distance(
        rel_a.unsqueeze(0),
        rel_b.unsqueeze(0),
    )
    return float(dist.item())


def compute_D_med(poses: Sequence[Dict], medoid_pose: Dict) -> float:
    """
    Step 5 – median of geodesic distances between medoid and all samples.
    """
    if not poses:
        return float("inf")
    distances = [pose_rotation_distance(p, medoid_pose) for p in poses]
    return float(np.median(distances))


def compute_D_bias(original_pose: Optional[Dict], medoid_pose: Dict) -> float:
    """
    Step 6 – bias relative to the original head-tail prediction.
    """
    if not original_pose:
        return 0.0
    return pose_rotation_distance(original_pose, medoid_pose)


def select_best_sequence(seqs_results: Sequence[Dict]) -> Optional[Dict]:
    """
    Step 8 – pick the sequence with minimal total discrepancy.
    """
    if not seqs_results:
        return None
    best = min(seqs_results, key=lambda item: item.get("D_total", float("inf")))
    return best


def run_interpose_lite(
    head_image_path: str,
    tail_image_path: str,
    interpolator: DiskInterpolationAdapter,
    dust3r_model,
    *,
    sample: Dict,
    device: str,
    args,
    original_pose: Optional[Dict],
    image_cache: Optional[ImageCache],
) -> Optional[Dict]:
    """
    Step 7/8 – execute the InterPose-Lite workflow and return the winning sequence info.
    """
    sequences = generate_interpolation_variants(head_image_path, tail_image_path, interpolator)
    seq_results: List[Dict] = []
    for idx, seq in enumerate(sequences, start=1):
        uniform_subset = select_three_middle_frames(seq)
        rng = random.Random(args.seed + idx * 97)
        poses = sample_poses_for_sequence(
            sequence_frames=seq,
            head=head_image_path,
            tail=tail_image_path,
            dust3r_model=dust3r_model,
            sample=sample,
            device=device,
            args=args,
            rng=rng,
            uniform_subset=uniform_subset,
            image_cache=image_cache,
        )
        if not poses:
            continue
        medoid_pose = compute_medoid_pose(poses)
        d_med = compute_D_med(poses, medoid_pose)
        d_bias = compute_D_bias(original_pose, medoid_pose)
        seq_results.append(
            {
                "sequence_id": f"seq{idx}",
                "poses": poses,
                "medoid_pose": medoid_pose,
                "uniform_subset": uniform_subset,
                "D_med": d_med,
                "D_bias": d_bias,
                "D_total": d_med + d_bias,
                "frame_paths": list(seq),
            }
        )
    return select_best_sequence(seq_results)


def _prepare_interpolator(sample: Dict) -> DiskInterpolationAdapter:
    frames = [FrameInfo.from_raw(entry) for entry in sample.get("candidate_frames", []) if entry.get("path")]
    return DiskInterpolationAdapter(frames)


def _run_original_pose(sample: Dict, model, device: str, args, image_cache: Optional[ImageCache]) -> Optional[Dict]:
    base_paths = sample.get("base_image_paths", [])
    if len(base_paths) < 2:
        return None
    image_paths = [base_paths[0], base_paths[-1]]
    try:
        return _run_sequence(model, sample, device, args, image_paths, image_cache=image_cache)
    except Exception as exc:
        scene_name = sample.get("scene_name", "unknown")
        print(f"[WARN] Baseline DUSt3R run failed for {scene_name}: {exc}")
        return None


def rotation_angle_between(pose_a: Dict, pose_b: Dict) -> float:
    """Compute the angular difference (degrees) between two DUSt3R pose predictions."""
    radians = pose_rotation_distance(pose_a, pose_b)
    if not math.isfinite(radians):
        return float("inf")
    return math.degrees(radians)


def select_pose_with_gating(
    baseline_result: Dict,
    interpose_sequence: Optional[Dict],
    angle_threshold_deg: float = 40.0,
) -> Tuple[Dict, str, Dict]:
    """
    Choose between baseline and InterPose outputs using confidence + rotation checks.
    Returns (selected_pose_dictionary, selection_mode, gating_metadata).
    """
    selection_mode = "baseline"
    selected_pose = baseline_result
    gating_info: Dict[str, Optional[float]] = {
        "conf_baseline": _target_confidence_value(baseline_result),
        "conf_interpose": None,
        "rotation_delta_deg": None,
    }

    if interpose_sequence:
        interpose_pose = interpose_sequence["medoid_pose"]
        conf_inter = _target_confidence_value(interpose_pose)
        gating_info["conf_interpose"] = conf_inter

        if math.isfinite(conf_inter):
            conf_base_cmp = gating_info["conf_baseline"] if math.isfinite(gating_info["conf_baseline"]) else float("-inf")
            if conf_inter >= conf_base_cmp:
                delta_deg = rotation_angle_between(baseline_result, interpose_pose)
                gating_info["rotation_delta_deg"] = delta_deg
                if delta_deg <= angle_threshold_deg:
                    selection_mode = "interpose"
                    selected_pose = interpose_pose
        # If interpose confidence is invalid, we keep the baseline result.

    selected_pose.setdefault("interp_debug", {})
    selected_pose["interp_debug"]["selection_mode"] = selection_mode
    selected_pose["interp_debug"]["selection_conf_baseline"] = gating_info["conf_baseline"]
    if interpose_sequence:
        interpose_sequence.setdefault("selection_debug", {})
        interpose_sequence["selection_debug"].update(gating_info)

    return selected_pose, selection_mode, gating_info


def run_full_pipeline_for_sample(
    sample: Dict,
    model,
    device: str,
    args,
    head: str,
    tail: str,
    image_cache: ImageCache,
) -> Tuple[Dict, Optional[Dict]]:
    """
    Always compute the baseline pose and optionally the InterPose-Lite pose.
    """
    baseline_result = run_baseline_only_selection(sample, model, device, args, image_cache)
    interpose_sequence = None

    if not BASELINE_ONLY_MODE:
        try:
            interpolator = _prepare_interpolator(sample)
        except ValueError as exc:
            scene_id = sample.get("scene_name", "unknown")
            print(f"[WARN] {scene_id}: {exc}. Skipping InterPose-Lite.")
        else:
            interpose_sequence = run_interpose_lite(
                head,
                tail,
                interpolator,
                model,
                sample=sample,
                device=device,
                args=args,
                original_pose=baseline_result,
                image_cache=image_cache,
            )
            if not interpose_sequence:
                scene_id = sample.get("scene_name", "unknown")
                print(f"[WARN] InterPose-Lite failed to produce poses for sample {scene_id}.")

    return baseline_result, interpose_sequence


def _log_run_paths(label: str, paths: Sequence[str]):
    print(f"[DEBUG] {label}:")
    for entry in paths:
        print(f"    - {entry}")


def _target_confidence_value(result: Dict) -> float:
    conf = result.get("confidence")
    return float(conf) if conf is not None else float("nan")


def run_baseline_only_selection(sample: Dict, model, device: str, args, image_cache: Optional[ImageCache]) -> Dict:
    base_paths = sample.get("base_image_paths") or sample.get("image_paths", [])
    if len(base_paths) < 2:
        raise ValueError("Need at least two images for baseline pose.")
    run_paths = [base_paths[0], base_paths[-1]]
    _log_run_paths("Baseline-only run paths", run_paths)
    base_result = _run_sequence(model, sample, device, args, run_paths, image_cache=image_cache)
    conf_val = _target_confidence_value(base_result)
    conf_msg = f"{conf_val:.4f}" if math.isfinite(conf_val) else "nan"
    print(f"[DEBUG] Baseline-only selection: conf={conf_msg}")
    base_result.setdefault("interp_debug", {})
    base_result["interp_debug"].update(
        {
            "mode": "baseline_only",
            "base_paths": list(base_paths),
            "run_paths": list(run_paths),
            "selected_frames": [],
            "candidate_frames": [],
        }
    )
    base_result["selected_stage"] = "baseline_only"
    return base_result


def debug_gt_relative_rotation(gt_entry: Optional[Dict], scene_id: str):
    if not gt_entry:
        print(f"[DEBUG] {scene_id}: GT entry missing; cannot compute relative rotation.")
        return
    try:
        rot1 = get_c2w_rotation_from_gt_dict(gt_entry["img1"])
        rot2 = get_c2w_rotation_from_gt_dict(gt_entry["img2"])
    except Exception as exc:
        print(f"[DEBUG] {scene_id}: Failed to parse GT rotation ({exc}).")
        return
    if rot1 is None or rot2 is None:
        print(f"[DEBUG] {scene_id}: GT rotation incomplete.")
        return
    rot_rel = rot1.T @ rot2
    rot_rel_tensor = torch.from_numpy(rot_rel).unsqueeze(0).to(torch.float64)
    identity = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    angle = rotmat_geodesic_distance(identity, rot_rel_tensor).item() * 180.0 / math.pi
    print(f"[DEBUG] {scene_id}: GT-only relative rotation = {angle:.3f}°")


def process_sample(sample: Dict, model, device: str, args, debug_dir: Optional[str]) -> Optional[Dict]:
    scene_id = sample["scene_name"]
    if globals().get("DEBUG_GT_ROTATION", False):
        debug_gt_relative_rotation(sample.get("gt"), scene_id)

    base_paths = sample.get("base_image_paths", [])
    if len(base_paths) < 2:
        print(f"[WARN] Sample {scene_id} is missing head/tail images. Skipping.")
        return None

    head, tail = base_paths[0], base_paths[-1]
    image_cache = ImageCache(args.dust3r_image_size)
    baseline_result, interpose_sequence = run_full_pipeline_for_sample(
        sample, model, device, args, head, tail, image_cache
    )
    selected_pose, selection_mode, gating_info = select_pose_with_gating(baseline_result, interpose_sequence)

    selection_summary = {
        "selected_pose": selected_pose,
        "selection_mode": selection_mode,
        "baseline_result": baseline_result,
        "interpose_sequence": interpose_sequence,
        "gating_info": gating_info,
    }

    if debug_dir and args.save_debug_json:
        rot_matrix = selected_pose["pred_pair"][0, :3, :3].detach().cpu().numpy().tolist()
        write_scene_debug_json(debug_dir, "debug_interpose_lite", scene_id, "ok", rot_matrix)
        if interpose_sequence:
            subset_frames = interpose_sequence.get("uniform_subset") or []
            write_interpolation_debug_json(
                debug_dir,
                "debug_interpose_lite_frames",
                scene_id,
                {
                    "selected_stage": interpose_sequence.get("sequence_id", "baseline_only"),
                    "final_confidence": selected_pose.get("confidence"),
                    "sequence_paths": interpose_sequence.get("frame_paths"),
                    "run_sequence_paths": [head] + subset_frames + [tail],
                    "stage_runs": [
                        {
                            "label": pose.get("interpose_label"),
                            "subset": pose.get("interpose_subset"),
                            "r_err": pose.get("r_err"),
                        }
                        for pose in interpose_sequence.get("poses", [])
                    ],
                    "interp_iter_max": 3,
                    "candidate_frames": sample.get("candidate_frames"),
                },
            )
    return selection_summary


def main():
    args = parse_args()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable. Falling back to CPU.")
        device = "cpu"
    if device == "cuda" and "CUDA_LAUNCH_BLOCKING" not in os.environ:
        print("[INFO] CUDA_LAUNCH_BLOCKING=1 is recommended for debugging.")

    set_random_seeds(args.seed)
    model = load_dust3r_model(device, args.model_path)

    samples = load_samples_from_files(
        args.index_txt_path,
        args.gt_npy_path,
        args.data_root,
        args.interpolated_dir,
        args.use_original_endpoints,
        args.test_only,
    )

    all_r_errors: List[float] = []
    all_t_errors: List[float] = []
    all_predicted_poses: Dict[str, np.ndarray] = {}
    debug_root = args.output_dir if args.save_debug_json else None

    for sample in samples:
        scene_id = sample["scene_name"]
        print(f"[INFO] Running InterPose-Lite on sample {scene_id}")
        try:
            selection_summary = process_sample(sample, model, device, args, debug_root)
        except Exception as exc:
            if is_illegal_mem_error(exc):
                print(f"[WARN] Sample {scene_id} skipped due to CUDA illegal memory access.")
                safe_empty_cuda_cache()
                continue
            print(f"[WARN] Unexpected error on sample {scene_id}: {exc}")
            continue
        if not selection_summary:
            continue

        selected_pose = selection_summary["selected_pose"]
        scene_pred = selected_pose["pred_pair"].detach().cpu().numpy()
        all_predicted_poses[scene_id] = scene_pred

        all_r_errors.append(selected_pose["r_err"])
        all_t_errors.append(selected_pose["t_err"])

        selection_mode = selection_summary["selection_mode"]
        interpose_sequence = selection_summary.get("interpose_sequence")
        gating_info = selection_summary.get("gating_info", {})
        if selection_mode == "interpose" and interpose_sequence:
            delta_val = gating_info.get("rotation_delta_deg")
            delta_msg = f"{delta_val:.2f}" if delta_val is not None and math.isfinite(delta_val) else "nan"
            print(
                f"[INFO] {scene_id}: selected InterPose {interpose_sequence['sequence_id']} "
                f"(D_med={interpose_sequence['D_med']:.4f}, D_bias={interpose_sequence['D_bias']:.4f}, "
                f"delta={delta_msg}°)"
            )
        else:
            conf_val = gating_info.get("conf_baseline")
            conf_msg = f"{conf_val:.4f}" if conf_val is not None and math.isfinite(conf_val) else "nan"
            print(f"[INFO] {scene_id}: selected baseline pose (confidence={conf_msg})")

    if args.save_pose_path:
        os.makedirs(os.path.dirname(args.save_pose_path), exist_ok=True)
        np.save(args.save_pose_path, all_predicted_poses)
        print(f"[INFO] Saved {len(all_predicted_poses)} pose entries to {args.save_pose_path}")

    print_summary_report(all_r_errors, all_t_errors, args.eval_mode)


if __name__ == "__main__":
    main()
