from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set

# Default to GPU0 + INT8 unless explicitly overridden.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("QUANT_MODE", "8bit")

from .config import RunConfig
from .dataset import iter_samples
from .debug_saver import DebugSaver
from .depth import depth_to_image, load_depth, load_rgb, normalize_depth
from .eval import EvalStats, evaluate_sample
from .model_runner import QwenBaseline
from .normalizer import normalize_output, extract_check
from .prompt_builder import (
    build_debate_critic_prompt,
    build_debate_proposer_prompt,
    build_debate_refiner_prompt,
    build_grounding_prompt,
    build_verify_proposal_prompt,
    build_repair_prompt,
    build_routing_prompt,
    build_user_prompt,
    build_verify_prompt,
)
from .regions import RLEDecodeError, compute_pair_proxies, compute_region_features
from .run_logger import log_event


class BadSampleSkipper:
    def __init__(
        self,
        enabled: bool,
        split: str,
        log_path: Optional[str],
        max_skip: int,
        max_skip_ratio: float,
        skip_error_types: Optional[Set[str]],
        print_summary: bool,
    ):
        self.enabled = enabled
        self.split = split
        self.log_path = Path(log_path) if (enabled and log_path) else None
        self.log_file = None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_file = self.log_path.open("w", encoding="utf-8")
        self.max_skip = max_skip if max_skip > 0 else None
        self.max_skip_ratio = max_skip_ratio if max_skip_ratio > 0 else None
        self.skip_error_types = {et.strip() for et in skip_error_types} if skip_error_types else None
        self.print_summary = print_summary and enabled
        self.skipped = 0
        self.processed = 0
        self.failure_counts: Counter[str] = Counter()

    def handle(self, sample, stage: str, exc: Exception) -> bool:
        if not self.enabled:
            raise exc
        if self.skip_error_types and stage not in self.skip_error_types:
            raise exc
        error_type = stage
        entry = {
            "sample_id": sample.sample_id,
            "split": self.split,
            "stage": stage,
            "error_type": error_type,
            "error_msg": str(exc),
            "rgb_path": str(sample.rgb_path),
            "depth_path": str(sample.depth_path),
            "num_regions": len(sample.rles),
        }
        if self.log_file:
            self.log_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self.log_file.flush()
        self.skipped += 1
        self.failure_counts[error_type] += 1
        self._enforce_limits()
        return True

    def _enforce_limits(self) -> None:
        if self.max_skip is not None and self.skipped > self.max_skip:
            raise RuntimeError(
                f"Exceeded max_skip={self.max_skip} (skipped={self.skipped})"
            )
        if self.max_skip_ratio is not None:
            if self.processed == 0:
                if self.skipped > 0:
                    raise RuntimeError(
                        "Skip ratio exceeded before any sample processed (skipped first sample)."
                    )
            else:
                ratio = self.skipped / self.processed
                if ratio > self.max_skip_ratio:
                    raise RuntimeError(
                        f"Skip ratio {ratio:.4f} exceeded limit {self.max_skip_ratio:.4f}"
                    )

    def record_success(self) -> None:
        if self.enabled:
            self.processed += 1
        else:
            self.processed += 1

    def summary_payload(self) -> Optional[Dict[str, object]]:
        if not self.enabled:
            return None
        ratio = (self.skipped / self.processed) if self.processed else 0.0
        top_errors = self.failure_counts.most_common(3)
        return {
            "split": self.split,
            "processed": self.processed,
            "skipped": self.skipped,
            "skip_ratio": ratio,
            "top_error_types": top_errors,
            "log_path": str(self.log_path) if self.log_path else None,
        }

    def emit_summary(self) -> None:
        if not self.print_summary:
            return
        payload = self.summary_payload()
        if not payload:
            return
        top_errors = ", ".join(f"{name}={count}" for name, count in payload["top_error_types"])
        print(
            "[skip] processed="
            f"{payload['processed']} skipped={payload['skipped']} ratio={payload['skip_ratio']:.4f} "
            f"top_errors=[{top_errors if top_errors else 'none'}]"
        )

    def close(self) -> None:
        if self.log_file:
            self.log_file.close()


JSON_PATTERN = re.compile(r"\{.*\}", re.DOTALL)
TASK_TYPE_LINE = re.compile(r"^TASK_TYPE\s*=\s*([a-z_]+)\s*$", re.IGNORECASE | re.MULTILINE)
TASK_TYPE_PATTERN = re.compile(r"task_type\s*[:=]\s*([a-z_]+)", re.IGNORECASE)
USED_REGIONS_LINE = re.compile(
    r"^USED_REGIONS\s*=\s*\[\s*([^\]]*)\s*\]\s*$",
    re.IGNORECASE | re.MULTILINE,
)
USED_REGIONS_BRACKETS = re.compile(r"used_regions?\s*[:=]\s*\[([^\]]*)\]", re.IGNORECASE)
USED_REGIONS_INLINE = re.compile(r"used_regions?\s*[:=]\s*([0-9,\s]+)", re.IGNORECASE)
KNOWN_TASKS = {"left_right", "count", "mcq", "distance"}
GROUP_KEYWORDS = [
    ("buffer masks", "buffer"),
    ("buffer regions", "buffer"),
    ("buffer region", "buffer"),
    ("buffers", "buffer"),
    ("buffer", "buffer"),
    ("pallet masks", "pallet"),
    ("pallets", "pallet"),
    ("pallet", "pallet"),
    ("shelf", "shelf"),
    ("transporters", "transporter"),
    ("transporter", "transporter"),
]
MCQ_KEYWORDS = {
    "leftmost": "leftmost",
    "rightmost": "rightmost",
    "nearest": "nearest",
    "closest": "nearest",
    "farthest": "farthest",
    "furthest": "farthest",
}


@dataclass
class Proposal:
    answer: str
    used_regions: List[int]
    evidence: str


@dataclass
class StrategyFlags:
    use_debate: bool
    use_cot: bool
    use_verify: bool


MODE_MAP = {
    "baseline": StrategyFlags(False, False, False),
    "baseline+verify": StrategyFlags(False, False, True),
    "cot": StrategyFlags(False, True, False),
    "cot+verify": StrategyFlags(False, True, True),
    "debate": StrategyFlags(True, False, False),
    "debate+cot": StrategyFlags(True, True, False),
    "debate+cot+verify": StrategyFlags(True, True, True),
    "all": StrategyFlags(True, True, True),
    "full": StrategyFlags(True, True, True),
}


def parse_mode(mode: str) -> StrategyFlags:
    key = (mode or "baseline").strip().lower().replace(" ", "")
    if key in MODE_MAP:
        return MODE_MAP[key]
    raise ValueError(f"Unsupported mode={mode!r}. Allowed: {', '.join(sorted(MODE_MAP))}")


def extract_json_payload(raw_text: str) -> Optional[Dict[str, object]]:
    match = JSON_PATTERN.search(raw_text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def parse_used_regions(
    payload: Optional[Dict[str, object]],
    raw_text: Optional[str] = None,
) -> Optional[List[int]]:
    if payload:
        regions = payload.get("used_regions")
        if isinstance(regions, list):
            cleaned: List[int] = []
            for item in regions:
                try:
                    value = int(item)
                except (TypeError, ValueError):
                    continue
                if value < 0:
                    continue
                cleaned.append(value)
            if cleaned:
                return cleaned
    if raw_text:
        match = USED_REGIONS_LINE.search(raw_text)
        values = match.group(1) if match else None
        if values is None:
            match = USED_REGIONS_BRACKETS.search(raw_text)
            values = match.group(1) if match else None
        if values is None:
            match = USED_REGIONS_INLINE.search(raw_text)
            values = match.group(1) if match else None
        if values is not None:
            cleaned = []
            for part in values.split(","):
                part = part.strip()
                if not part:
                    continue
                try:
                    value = int(part)
                except ValueError:
                    continue
                if value < 0:
                    continue
                cleaned.append(value)
            return cleaned
    return None


def parse_task_type(
    payload: Optional[Dict[str, object]],
    raw_text: Optional[str] = None,
) -> Optional[str]:
    if payload:
        task_type = str(payload.get("task_type", "")).strip().lower()
        if task_type in KNOWN_TASKS:
            return task_type
    if raw_text:
        match = TASK_TYPE_LINE.search(raw_text)
        if match:
            candidate = match.group(1).strip().lower()
            if candidate in KNOWN_TASKS:
                return candidate
        match = TASK_TYPE_PATTERN.search(raw_text)
        if match:
            candidate = match.group(1).strip().lower()
            if candidate in KNOWN_TASKS:
                return candidate
        lowered = raw_text.lower()
        hits = [task for task in KNOWN_TASKS if task in lowered]
        if len(hits) == 1:
            return hits[0]
    return None


def infer_task_type_from_question(question: str) -> Optional[str]:
    text = (question or "").lower()
    if "distance" in text or "how far" in text:
        return "distance"
    if "how many" in text or "number of" in text:
        return "count"
    if "left" in text or "right" in text:
        return "left_right"
    if "option" in text or "choice" in text or "which" in text:
        return "mcq"
    return None


def parse_mask_groups(question: str, num_masks: int) -> Dict[str, List[int]]:
    text = (question or "").lower()
    parts = text.split("<mask>")
    current_label: Optional[str] = None
    group_for_mask: List[Optional[str]] = []
    for idx in range(num_masks):
        segment = parts[idx] if idx < len(parts) else ""
        last_label = current_label
        last_pos = -1
        for keyword, label in GROUP_KEYWORDS:
            pos = segment.rfind(keyword)
            if pos > last_pos:
                last_pos = pos
                last_label = label
        current_label = last_label
        group_for_mask.append(current_label)
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, label in enumerate(group_for_mask):
        if label:
            groups[label].append(idx)
    return dict(groups)


def _find_buffer_target(question: str) -> Optional[str]:
    text = (question or "").lower()
    if "right buffer" in text:
        return "right"
    if "left buffer" in text:
        return "left"
    if "middle buffer" in text or "center buffer" in text:
        return "middle"
    return None


def _centroid_distance(a: tuple, b: tuple) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _select_extreme_index(
    indices: List[int],
    region_features: List,
    kind: str,
) -> Optional[int]:
    if not indices:
        return None
    if kind == "rightmost":
        return max(indices, key=lambda i: region_features[i].centroid[0])
    if kind == "leftmost":
        return min(indices, key=lambda i: region_features[i].centroid[0])
    return None


def _select_reference_index(
    groups: Dict[str, List[int]],
    question: str,
) -> Optional[int]:
    text = (question or "").lower()
    if "shelf" in text and groups.get("shelf"):
        return groups["shelf"][0]
    if "transporter" in text and groups.get("transporter"):
        return groups["transporter"][0]
    if "buffer" in text and groups.get("buffer"):
        return groups["buffer"][0]
    return None


def _format_proposal_answer(task_type: str, value: float | int | str) -> str:
    if task_type == "distance":
        try:
            return f"{float(value):.2f}"
        except (TypeError, ValueError):
            return "0.00"
    if task_type in {"count", "mcq"}:
        try:
            return str(int(value))
        except (TypeError, ValueError):
            return "0"
    if task_type == "left_right":
        return "right" if str(value).lower().startswith("r") else "left"
    return str(value)


def build_proposal(
    task_type: str,
    question: str,
    region_features: List,
) -> Proposal:
    num_masks = len(region_features)
    groups = parse_mask_groups(question, num_masks)
    task_type = task_type or "unknown"

    if task_type == "left_right":
        if num_masks >= 2:
            dx = region_features[0].centroid[0] - region_features[1].centroid[0]
            eps = 2.0
            if dx > eps:
                answer = "right"
            elif dx < -eps:
                answer = "left"
            else:
                answer = "left" if dx <= 0 else "right"
            return Proposal(answer, [0, 1], f"dx={dx:.1f}px")
        return Proposal("left", [], "dx=na")

    if task_type == "count":
        buffer_indices = groups.get("buffer", [])
        pallet_indices = groups.get("pallet", [])
        if not pallet_indices:
            pallet_indices = list(range(num_masks))
        target = _find_buffer_target(question)
        if target and buffer_indices:
            ordered = sorted(buffer_indices, key=lambda i: region_features[i].centroid[0])
            if target == "left":
                target_idx = ordered[0]
            elif target == "right":
                target_idx = ordered[-1]
            else:
                target_idx = ordered[len(ordered) // 2]
            assignments: Dict[int, List[int]] = defaultdict(list)
            for p in pallet_indices:
                p_centroid = region_features[p].centroid
                nearest = min(
                    buffer_indices,
                    key=lambda b: _centroid_distance(
                        p_centroid, region_features[b].centroid
                    ),
                )
                assignments[nearest].append(p)
            candidates = sorted(assignments.get(target_idx, []))
            answer = _format_proposal_answer(task_type, len(candidates))
            return Proposal(answer, candidates, f"buffer={target}; pallets={len(candidates)}")
        candidates = sorted(pallet_indices)
        answer = _format_proposal_answer(task_type, len(candidates))
        return Proposal(answer, candidates, f"pallets={len(candidates)}")

    if task_type == "distance":
        text = (question or "").lower()
        candidate_indices = groups.get("pallet", []) or list(range(num_masks))
        reference_idx = _select_reference_index(groups, question)
        extreme_kind = None
        if "rightmost" in text:
            extreme_kind = "rightmost"
        elif "leftmost" in text:
            extreme_kind = "leftmost"
        chosen_idx = (
            _select_extreme_index(candidate_indices, region_features, extreme_kind)
            if extreme_kind
            else None
        )
        if chosen_idx is None and len(candidate_indices) >= 1:
            chosen_idx = candidate_indices[0]
        used = []
        if chosen_idx is not None:
            used.append(chosen_idx)
        if reference_idx is not None and reference_idx not in used:
            used.append(reference_idx)
        if len(used) < 2 and num_masks >= 2:
            used = [0, 1]
        used = normalize_used_regions_for_task(task_type, used) or []
        proxies = compute_pair_proxies(region_features, used) or {}
        d_xy = proxies.get("d_xy", 0.0)
        d_z = proxies.get("d_z", 0.0)
        answer = _format_proposal_answer(task_type, d_xy * 0.01)
        evidence = f"rule={extreme_kind or 'pair'}; d_xy={d_xy:.1f}; d_z={d_z:.3f}"
        return Proposal(answer, used, evidence)

    if task_type == "mcq":
        text = (question or "").lower()
        rule = None
        for key, label in MCQ_KEYWORDS.items():
            if key in text:
                rule = label
                break
        candidate_indices: List[int] = []
        if "buffer" in text and groups.get("buffer"):
            candidate_indices = groups["buffer"]
        elif "pallet" in text and groups.get("pallet"):
            candidate_indices = groups["pallet"]
        elif "transporter" in text and groups.get("transporter"):
            candidate_indices = groups["transporter"]
        else:
            candidate_indices = list(range(num_masks))
        selected_idx = None
        if rule in {"leftmost", "rightmost"}:
            selected_idx = _select_extreme_index(candidate_indices, region_features, rule)
        elif rule in {"nearest", "farthest"}:
            ref_idx = _select_reference_index(groups, question)
            if ref_idx is not None:
                ref_centroid = region_features[ref_idx].centroid
                if rule == "nearest":
                    selected_idx = min(
                        candidate_indices,
                        key=lambda i: _centroid_distance(
                            region_features[i].centroid, ref_centroid
                        ),
                    )
                else:
                    selected_idx = max(
                        candidate_indices,
                        key=lambda i: _centroid_distance(
                            region_features[i].centroid, ref_centroid
                        ),
                    )
        if selected_idx is None and candidate_indices:
            selected_idx = candidate_indices[0]
        answer = _format_proposal_answer(task_type, selected_idx if selected_idx is not None else 0)
        evidence = f"rule={rule or 'first'}; idx={selected_idx if selected_idx is not None else 0}"
        used_regions = [selected_idx] if selected_idx is not None else []
        return Proposal(answer, used_regions, evidence)

    return Proposal("0", [], "none")


def normalize_used_regions_for_task(
    task_type: str,
    used_regions: Optional[List[int]],
) -> Optional[List[int]]:
    if used_regions is None:
        return None
    cleaned = sorted({idx for idx in used_regions if idx >= 0})
    if task_type == "distance" and len(cleaned) > 2:
        cleaned = cleaned[:2]
    return cleaned


def build_distance_proxy(
    region_features: List,
    used_regions: Optional[List[int]],
) -> Optional[str]:
    if not used_regions or len(used_regions) < 2:
        return None
    proxies = compute_pair_proxies(region_features, used_regions)
    if not proxies:
        return None
    return f"PROXY=d_xy:{proxies['d_xy']:.1f},d_z:{proxies['d_z']:.3f}"


def format_grounding_hints(
    payload: Optional[Dict[str, object]],
    used_regions: Optional[List[int]],
    raw_text: Optional[str] = None,
) -> str:
    parts: List[str] = []
    if used_regions is not None:
        formatted = format_used_regions(used_regions)
        if formatted is not None:
            parts.append(f"USED_REGIONS={formatted}")
    return "; ".join(parts) if parts else "none"


def format_used_regions(used_regions: Optional[List[int]]) -> Optional[str]:
    if used_regions is None:
        return None
    return "[" + ",".join(str(item) for item in used_regions) + "]"


def build_proposal_metrics(
    stats: EvalStats,
    proposal_accept: Counter[str],
    proposal_corrected: Counter[str],
    proposal_unknown: Counter[str],
    config: RunConfig,
) -> Dict[str, object]:
    total = sum(stats.totals.values())
    correct = sum(stats.correct.values())
    overall = (correct / total) if total else 0.0
    accept_total = sum(proposal_accept.values())
    corrected_total = sum(proposal_corrected.values())
    known_total = accept_total + corrected_total
    accept_rate = (accept_total / known_total) if known_total else 0.0
    corrected_rate = (corrected_total / known_total) if known_total else 0.0
    per_task_check: Dict[str, Dict[str, float]] = {}
    for task in stats.totals.keys():
        accept = proposal_accept.get(task, 0)
        corrected = proposal_corrected.get(task, 0)
        unknown = proposal_unknown.get(task, 0)
        denom = accept + corrected
        per_task_check[task] = {
            "accept": float(accept),
            "corrected": float(corrected),
            "unknown": float(unknown),
            "accept_rate": (accept / denom) if denom else 0.0,
            "corrected_rate": (corrected / denom) if denom else 0.0,
        }
    return {
        "overall_accuracy": overall,
        "per_task_accuracy": stats.to_dict(),
        "accept_rate": accept_rate,
        "corrected_rate": corrected_rate,
        "per_task_check": per_task_check,
        "config": {
            "mode": config.mode,
            "max_new_tokens": config.max_new_tokens,
            "depth_mode": config.depth_mode,
            "percentile_low": config.percentile_low,
            "percentile_high": config.percentile_high,
            "force_routing": config.force_routing,
            "use_proposal_verify": config.use_proposal_verify,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Codex baseline runner (Phase-1)")
    parser.add_argument("--root", required=True, help="Dataset root (DLCV_Final1)")
    parser.add_argument("--split", default="val", help="Dataset split (default: val)")
    parser.add_argument("--output", default="output/baseline_val.jsonl")
    parser.add_argument("--metrics", default="output/baseline_val_metrics.json")
    parser.add_argument(
        "--depth_mode",
        default="linear",
        choices=["linear", "percentile"],
        help="Depth normalization strategy",
    )
    parser.add_argument("--percentile_low", type=float, default=1.0)
    parser.add_argument("--percentile_high", type=float, default=99.0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--include_iqr", action="store_true")
    parser.add_argument("--model_path", default="/home/sttai/DLCV_FINAL/Qwen_full")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument(
        "--mode",
        default="debate+cot+verify",
        help="Strategy mode (baseline, cot, debate, verify combos)",
    )
    parser.add_argument(
        "--force_routing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Always run routing (ignore dataset task_type/category)",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument(
        "--use_proposal_verify",
        action="store_true",
        help="Enable heuristic proposal + LLM verification pipeline",
    )
    parser.add_argument("--debug_dir", default=None, help="Directory to save debug samples (off by default)")
    parser.add_argument("--debug_save_k", type=int, default=0, help="Max debug samples to save")
    parser.add_argument("--debug_save_on_fail", action="store_true", help="Save sample when normalization/eval fails")
    parser.add_argument("--debug_save_images", action="store_true", help="Also save RGB/depth images (expensive)")
    parser.add_argument("--skip_bad_samples", action="store_true", help="Skip samples that raise errors mid-pipeline")
    parser.add_argument("--bad_sample_log", default=None, help="Optional JSONL log for skipped samples")
    parser.add_argument("--max_skip", type=int, default=0, help="Abort if skipped samples exceed this count (0=unlimited)")
    parser.add_argument(
        "--max_skip_ratio",
        type=float,
        default=0.0,
        help="Abort if skipped/processed exceeds this ratio (0=disabled)",
    )
    parser.add_argument(
        "--skip_error_types",
        default=None,
        help="Comma list of stage names to skip (default: skip any stage when enabled)",
    )
    parser.add_argument(
        "--print_skip_summary",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Print skip summary at the end (defaults to true when skipping is enabled)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = RunConfig(
        data_root=Path(args.root),
        split=args.split,
        output_path=Path(args.output),
        metrics_path=Path(args.metrics),
        depth_mode=args.depth_mode,
        percentile_low=args.percentile_low,
        percentile_high=args.percentile_high,
        include_iqr=args.include_iqr,
        max_samples=args.max_samples,
        model_path=Path(args.model_path),
        max_new_tokens=args.max_new_tokens,
        mode=args.mode,
        force_routing=args.force_routing,
        temperature=args.temperature,
        top_p=args.top_p,
        debug_dir=Path(args.debug_dir) if args.debug_dir else None,
        debug_save_k=args.debug_save_k,
        debug_save_on_fail=args.debug_save_on_fail,
        debug_save_images=args.debug_save_images,
        use_proposal_verify=args.use_proposal_verify,
    )
    strategy = parse_mode(config.mode)
    runner = QwenBaseline(config)
    debug_saver = DebugSaver(config)
    stats = EvalStats()
    proposal_accept: Counter[str] = Counter()
    proposal_corrected: Counter[str] = Counter()
    proposal_unknown: Counter[str] = Counter()
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    skip_types = (
        {item.strip() for item in args.skip_error_types.split(",") if item.strip()}
        if args.skip_error_types
        else None
    )
    print_skip_summary = (
        args.print_skip_summary
        if args.print_skip_summary is not None
        else args.skip_bad_samples
    )
    skipper = BadSampleSkipper(
        enabled=args.skip_bad_samples,
        split=config.split,
        log_path=args.bad_sample_log,
        max_skip=args.max_skip,
        max_skip_ratio=args.max_skip_ratio,
        skip_error_types=skip_types,
        print_summary=print_skip_summary,
    )
    log_event(
        "run_start",
        {
            "component": "run_baseline",
            "split": config.split,
            "depth_mode": config.depth_mode,
            "max_samples": config.max_samples,
            "output": str(config.output_path),
            "mode": config.mode,
            "force_routing": config.force_routing,
            "use_proposal_verify": config.use_proposal_verify,
        },
    )
    log_event(
        "inference_start",
        {
            "split": config.split,
            "max_samples": config.max_samples,
            "max_new_tokens": config.max_new_tokens,
            "mode": config.mode,
            "force_routing": config.force_routing,
            "use_proposal_verify": config.use_proposal_verify,
        },
    )
    processed = 0
    try:
        with config.output_path.open("w", encoding="utf-8") as log_f:
            for sample in iter_samples(config.data_root, config.split, config.max_samples):
                try:
                    rgb = load_rgb(sample.rgb_path)
                except Exception as exc:  # pylint: disable=broad-except
                    if skipper.handle(sample, "rgb_load", exc):
                        continue
                try:
                    depth_raw = load_depth(sample.depth_path)
                except Exception as exc:  # pylint: disable=broad-except
                    if skipper.handle(sample, "depth_load", exc):
                        continue
                try:
                    depth_norm, depth_info = normalize_depth(depth_raw, config)
                    depth_image = depth_to_image(depth_norm)
                except Exception as exc:  # pylint: disable=broad-except
                    if skipper.handle(sample, "depth_normalize", exc):
                        continue
                include_iqr = config.include_iqr
                try:
                    region_features = compute_region_features(
                        sample.rles, depth_norm, include_iqr
                    )
                except RLEDecodeError as exc:
                    if skipper.handle(sample, "rle_decode", exc):
                        continue
                except Exception as exc:  # pylint: disable=broad-except
                    if skipper.handle(sample, "region_features", exc):
                        continue
                region_lines = "\n".join(
                    feature.to_line(include_iqr) for feature in region_features
                )
                if not region_lines:
                    region_lines = "(none)"
                stage_payloads: Dict[str, Dict[str, object]] = {}
                stage_outputs: Dict[str, Dict[str, object]] = {}
                proposal_answer: Optional[str] = None
                proposal_evidence: Optional[str] = None
                task_type = (sample.category or "").strip().lower()
                if config.force_routing:
                    task_type = "unknown"
                if task_type not in KNOWN_TASKS:
                    task_type = "unknown"
                routing_source = "dataset" if task_type in KNOWN_TASKS else "model"
                if config.force_routing or task_type == "unknown":
                    fallback = infer_task_type_from_question(sample.question)
                    if fallback:
                        task_type = fallback
                        routing_source = "heuristic"
                        stage_outputs["routing"] = {
                            "raw_output": "",
                            "payload": None,
                            "task_type": task_type,
                            "source": routing_source,
                        }
                    else:
                        try:
                            routing_prompt = build_routing_prompt(
                                question=sample.question,
                                region_lines=region_lines,
                            )
                            routing_raw = runner.run(routing_prompt, rgb, depth_image)
                        except Exception as exc:  # pylint: disable=broad-except
                            if skipper.handle(sample, "routing", exc):
                                continue
                        routing_payload = extract_json_payload(routing_raw)
                        routed = parse_task_type(routing_payload, routing_raw)
                        if routed:
                            task_type = routed
                            routing_source = "model"
                        else:
                            routing_source = "unknown"
                        stage_outputs["routing"] = {
                            "raw_output": routing_raw,
                            "payload": routing_payload,
                            "task_type": task_type,
                            "source": routing_source,
                        }
                        stage_payloads["routing"] = {
                            "prompt": routing_prompt,
                            "raw_output": routing_raw,
                            "payload": routing_payload,
                        }
                if task_type == "distance" and not include_iqr:
                    include_iqr = True
                    try:
                        region_features = compute_region_features(
                            sample.rles, depth_norm, include_iqr
                        )
                    except RLEDecodeError as exc:
                        if skipper.handle(sample, "rle_decode", exc):
                            continue
                    except Exception as exc:  # pylint: disable=broad-except
                        if skipper.handle(sample, "region_features_iqr", exc):
                            continue
                    region_lines = "\n".join(
                        feature.to_line(include_iqr) for feature in region_features
                    )
                    if not region_lines:
                        region_lines = "(none)"
                proposal: Optional[Proposal] = None
                proposal_used: Optional[List[int]] = None
                proposal_check: Optional[str] = None
                final_raw_output = ""
                final_prompt = ""
                final_used_regions: Optional[List[int]] = None
                grounding_used = None
                debate_used = None
                debate_hints = "none"
                solve_used = None
                verify_used = None
                if config.use_proposal_verify:
                    proposal = build_proposal(task_type, sample.question, region_features)
                    proposal_used = normalize_used_regions_for_task(
                        task_type, proposal.used_regions
                    )
                    proposal_answer = proposal.answer or "0"
                    proposal_used_str = format_used_regions(proposal_used) or "[]"
                    proposal_evidence = proposal.evidence or "none"
                    stage_outputs["proposal"] = {
                        "proposal_answer": proposal_answer,
                        "proposal_used_regions": proposal_used,
                        "proposal_evidence": proposal_evidence,
                    }
                    stage_payloads["proposal"] = {
                        "proposal_answer": proposal_answer,
                        "proposal_used_regions": proposal_used_str,
                        "proposal_evidence": proposal_evidence,
                    }
                    try:
                        verify_prompt = build_verify_proposal_prompt(
                            task_type=task_type,
                            question=sample.question,
                            region_lines=region_lines,
                            proposal_answer=proposal_answer,
                            proposal_used_regions=proposal_used_str,
                            proposal_evidence=proposal_evidence,
                            use_cot=strategy.use_cot,
                        )
                        verify_raw = runner.run(verify_prompt, rgb, depth_image)
                    except Exception as exc:  # pylint: disable=broad-except
                        if skipper.handle(sample, "verify_proposal", exc):
                            continue
                    verify_payload = extract_json_payload(verify_raw)
                    verify_used = normalize_used_regions_for_task(
                        task_type, parse_used_regions(verify_payload, verify_raw)
                    )
                    proposal_check = extract_check(verify_raw) or "unknown"
                    stage_outputs["verify_proposal"] = {
                        "raw_output": verify_raw,
                        "payload": verify_payload,
                        "used_regions": verify_used,
                        "check": proposal_check,
                    }
                    stage_payloads["verify_proposal"] = {
                        "prompt": verify_prompt,
                        "raw_output": verify_raw,
                        "payload": verify_payload,
                    }
                    final_raw_output = verify_raw
                    final_prompt = verify_prompt
                    final_used_regions = verify_used or proposal_used
                else:
                    try:
                        grounding_prompt = build_grounding_prompt(
                            task_type=task_type,
                            question=sample.question,
                            region_lines=region_lines,
                        )
                        grounding_raw = runner.run(grounding_prompt, rgb, depth_image)
                    except Exception as exc:  # pylint: disable=broad-except
                        if skipper.handle(sample, "grounding", exc):
                            continue
                    grounding_payload = extract_json_payload(grounding_raw)
                    grounding_used = normalize_used_regions_for_task(
                        task_type, parse_used_regions(grounding_payload, grounding_raw)
                    )
                    grounding_hints = format_grounding_hints(
                        grounding_payload, grounding_used, grounding_raw
                    )
                    stage_outputs["grounding"] = {
                        "raw_output": grounding_raw,
                        "payload": grounding_payload,
                        "used_regions": grounding_used,
                    }
                    stage_payloads["grounding"] = {
                        "prompt": grounding_prompt,
                        "raw_output": grounding_raw,
                        "payload": grounding_payload,
                    }
                    debate_used = None
                    debate_hints = grounding_hints
                    count_candidates = (
                        grounding_used if task_type == "count" and grounding_used else None
                    )
                    if strategy.use_debate:
                        try:
                            proposer_prompt = build_debate_proposer_prompt(
                                task_type=task_type,
                                question=sample.question,
                                region_lines=region_lines,
                                grounding_hints=grounding_hints,
                            )
                            proposer_raw = runner.run(proposer_prompt, rgb, depth_image)
                        except Exception as exc:  # pylint: disable=broad-except
                            if skipper.handle(sample, "debate_proposer", exc):
                                continue
                        proposer_payload = extract_json_payload(proposer_raw)
                        try:
                            critic_prompt = build_debate_critic_prompt(
                                task_type=task_type,
                                question=sample.question,
                                region_lines=region_lines,
                                proposer_output=proposer_raw,
                            )
                            critic_raw = runner.run(critic_prompt, rgb, depth_image)
                        except Exception as exc:  # pylint: disable=broad-except
                            if skipper.handle(sample, "debate_critic", exc):
                                continue
                        critic_payload = extract_json_payload(critic_raw)
                        try:
                            refiner_prompt = build_debate_refiner_prompt(
                                task_type=task_type,
                                question=sample.question,
                                region_lines=region_lines,
                                proposer_output=proposer_raw,
                                critic_output=critic_raw,
                            )
                            refiner_raw = runner.run(refiner_prompt, rgb, depth_image)
                        except Exception as exc:  # pylint: disable=broad-except
                            if skipper.handle(sample, "debate_refiner", exc):
                                continue
                        refiner_payload = extract_json_payload(refiner_raw)
                        debate_used = normalize_used_regions_for_task(
                            task_type, parse_used_regions(refiner_payload, refiner_raw)
                        )
                        debate_hints = format_grounding_hints(
                            refiner_payload, debate_used, refiner_raw
                        )
                        stage_outputs["debate"] = {
                            "proposer": {"raw_output": proposer_raw, "payload": proposer_payload},
                            "critic": {"raw_output": critic_raw, "payload": critic_payload},
                            "refiner": {"raw_output": refiner_raw, "payload": refiner_payload},
                            "used_regions": debate_used,
                        }
                        stage_payloads["debate"] = {
                            "proposer": {"prompt": proposer_prompt, "raw_output": proposer_raw},
                            "critic": {"prompt": critic_prompt, "raw_output": critic_raw},
                            "refiner": {"prompt": refiner_prompt, "raw_output": refiner_raw},
                        }
                    distance_pair = None
                    if task_type == "distance":
                        distance_pair = debate_used or grounding_used
                        if distance_pair is not None:
                            distance_pair = normalize_used_regions_for_task(
                                task_type, distance_pair
                            )
                    distance_proxy = build_distance_proxy(region_features, distance_pair)
                    solve_hints = debate_hints
                    if task_type == "count" and count_candidates:
                        solve_hints = f"COUNT_CANDIDATES={format_used_regions(count_candidates)}"
                    elif task_type == "distance" and distance_proxy:
                        solve_hints = (
                            distance_proxy
                            if solve_hints == "none"
                            else f"{solve_hints}; {distance_proxy}"
                        )
                    if task_type == "count" and count_candidates:
                        required_used_regions = format_used_regions(count_candidates)
                    elif task_type == "distance" and distance_pair:
                        required_used_regions = format_used_regions(distance_pair)
                    else:
                        required_used_regions = format_used_regions(debate_used)
                    try:
                        solve_prompt = build_user_prompt(
                            task_type=task_type,
                            question=sample.question,
                            region_lines=region_lines,
                            strategy_mode=config.mode,
                            grounding_hints=solve_hints,
                            use_cot=strategy.use_cot,
                            required_used_regions=required_used_regions,
                        )
                    except Exception as exc:  # pylint: disable=broad-except
                        if skipper.handle(sample, "prompt_build", exc):
                            continue
                    try:
                        solve_raw = runner.run(solve_prompt, rgb, depth_image)
                    except Exception as exc:  # pylint: disable=broad-except
                        if skipper.handle(sample, "solve", exc):
                            continue
                    solve_payload = extract_json_payload(solve_raw)
                    solve_used = normalize_used_regions_for_task(
                        task_type, parse_used_regions(solve_payload, solve_raw)
                    )
                    if task_type == "count" and count_candidates and not solve_used:
                        solve_used = count_candidates
                    stage_outputs["solve"] = {
                        "raw_output": solve_raw,
                        "payload": solve_payload,
                        "used_regions": solve_used,
                    }
                    stage_payloads["solve"] = {
                        "prompt": solve_prompt,
                        "raw_output": solve_raw,
                        "payload": solve_payload,
                    }
                    final_raw_output = solve_raw
                    final_prompt = solve_prompt
                    verify_used = None
                    if strategy.use_verify:
                        try:
                            verify_prompt = build_verify_prompt(
                                task_type=task_type,
                                question=sample.question,
                                region_lines=region_lines,
                                grounding_hints=debate_hints,
                                solve_output=solve_raw,
                            )
                            verify_raw = runner.run(verify_prompt, rgb, depth_image)
                        except Exception as exc:  # pylint: disable=broad-except
                            if skipper.handle(sample, "verify", exc):
                                continue
                        verify_payload = extract_json_payload(verify_raw)
                        verify_used = normalize_used_regions_for_task(
                            task_type, parse_used_regions(verify_payload, verify_raw)
                        )
                        if task_type == "count" and count_candidates and not verify_used:
                            verify_used = count_candidates
                        stage_outputs["verify"] = {
                            "raw_output": verify_raw,
                            "payload": verify_payload,
                            "used_regions": verify_used,
                        }
                        stage_payloads["verify"] = {
                            "prompt": verify_prompt,
                            "raw_output": verify_raw,
                            "payload": verify_payload,
                        }
                        final_raw_output = verify_raw
                        final_prompt = verify_prompt
                    final_used_regions = solve_used or verify_used or debate_used or grounding_used
                try:
                    normalized = normalize_output(final_raw_output, task_type)
                except Exception as exc:  # pylint: disable=broad-except
                    if skipper.handle(sample, "normalize", exc):
                        continue
                if (not config.use_proposal_verify) and strategy.use_verify and normalized.parse_status in {"regex_fail", "json_bad"}:
                    try:
                        repair_prompt = build_repair_prompt(
                            task_type=task_type,
                            question=sample.question,
                            region_lines=region_lines,
                            grounding_hints=debate_hints,
                            failed_output=final_raw_output,
                        )
                        repair_raw = runner.run(repair_prompt, rgb, depth_image)
                    except Exception as exc:  # pylint: disable=broad-except
                        if skipper.handle(sample, "repair", exc):
                            continue
                    repair_payload = extract_json_payload(repair_raw)
                    stage_outputs["repair"] = {
                        "raw_output": repair_raw,
                        "payload": repair_payload,
                    }
                    stage_payloads["repair"] = {
                        "prompt": repair_prompt,
                        "raw_output": repair_raw,
                        "payload": repair_payload,
                    }
                    final_raw_output = repair_raw
                    final_prompt = repair_prompt
                    try:
                        normalized = normalize_output(final_raw_output, task_type)
                    except Exception as exc:  # pylint: disable=broad-except
                        if skipper.handle(sample, "normalize", exc):
                            continue
                gt_answer = sample.normalized_answer or ""
                try:
                    is_correct = evaluate_sample(
                        task_type, normalized.normalized_answer, gt_answer
                    )
                except Exception as exc:  # pylint: disable=broad-except
                    if skipper.handle(sample, "eval", exc):
                        continue
                stats.update(task_type, is_correct)
                if config.use_proposal_verify:
                    if proposal_check == "accept":
                        proposal_accept[task_type] += 1
                    elif proposal_check == "corrected":
                        proposal_corrected[task_type] += 1
                    else:
                        proposal_unknown[task_type] += 1
                fail_flag = normalized.parse_status in {"regex_fail", "json_bad"}
                if final_used_regions is None:
                    final_used_regions = solve_used or verify_used or debate_used or grounding_used
                log_entry = {
                    "sample_id": sample.sample_id,
                    "predicted_type": task_type,
                    "task_type_source": routing_source,
                    "question": sample.question,
                    "gt_answer": gt_answer,
                    "normalized_answer": normalized.normalized_answer,
                    "raw_output": final_raw_output,
                    "parse_status": normalized.parse_status,
                    "extracted_from": normalized.extracted_from,
                    "is_correct": is_correct,
                    "used_regions": final_used_regions,
                    "stages": stage_outputs,
                    "config": {
                        "mode": config.mode,
                        "max_new_tokens": config.max_new_tokens,
                        "depth_mode": config.depth_mode,
                        "percentile_low": config.percentile_low,
                        "percentile_high": config.percentile_high,
                        "force_routing": config.force_routing,
                        "use_proposal_verify": config.use_proposal_verify,
                    },
                    "depth_stats": depth_info,
                }
                if config.use_proposal_verify:
                    log_entry["proposal_answer"] = proposal_answer
                    log_entry["proposal_used_regions"] = proposal_used
                    log_entry["proposal_evidence"] = proposal_evidence
                    log_entry["proposal_check"] = proposal_check
                if normalized.raw_json is not None:
                    log_entry["model_json"] = normalized.raw_json
                log_f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
                debug_saver.maybe_save(
                    sample=sample,
                    region_lines=region_lines,
                    prompt=final_prompt,
                    raw_output=final_raw_output,
                    normalized=normalized,
                    depth_stats=depth_info,
                    is_correct=is_correct,
                    fail=fail_flag,
                    rgb_image=rgb,
                    depth_image=depth_image,
                    stage_payloads=stage_payloads,
                )
                processed += 1
                skipper.record_success()
    finally:
        skipper.close()
    log_event(
        "inference_end",
        {
            "split": config.split,
            "samples_processed": processed,
            "skipped_samples": skipper.skipped,
        },
    )
    if config.use_proposal_verify:
        metrics_payload = build_proposal_metrics(
            stats, proposal_accept, proposal_corrected, proposal_unknown, config
        )
        config.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        config.metrics_path.write_text(
            json.dumps(metrics_payload, indent=2), encoding="utf-8"
        )
    else:
        stats.save(config.metrics_path)
    skip_summary = skipper.summary_payload()
    log_event(
        "final_summary",
        {
            "component": "run_baseline",
            "samples_processed": processed,
            "per_task_accuracy": stats.to_dict(),
            "metrics_path": str(config.metrics_path),
            "skip_summary": skip_summary,
        },
    )
    skipper.emit_summary()
    print("Saved logs to", config.output_path)
    print("Saved metrics to", config.metrics_path)


if __name__ == "__main__":
    main()
