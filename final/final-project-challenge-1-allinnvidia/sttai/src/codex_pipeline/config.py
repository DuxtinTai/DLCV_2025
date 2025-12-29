from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional


DepthMode = Literal["linear", "percentile"]


@dataclass
class RunConfig:
    data_root: Path
    split: str = "val"
    output_path: Path = Path("output/baseline_val.jsonl")
    metrics_path: Path = Path("output/baseline_val_metrics.json")
    depth_mode: DepthMode = "linear"
    percentile_low: float = 1.0
    percentile_high: float = 99.0
    include_iqr: bool = True
    max_samples: Optional[int] = None
    debug_dir: Optional[Path] = None
    debug_save_k: int = 0
    debug_save_on_fail: bool = False
    debug_save_images: bool = False
    model_path: Path = Path("/home/sttai/DLCV_FINAL/Qwen_full")
    max_new_tokens: int = 32
    temperature: float = 0.0
    top_p: float = 1.0
    mode: str = "debate+cot+verify"
    force_routing: bool = True
    log_strategy: str = "baseline"
    use_proposal_verify: bool = False

    def __post_init__(self) -> None:
        self.data_root = Path(self.data_root)
        self.output_path = Path(self.output_path)
        self.metrics_path = Path(self.metrics_path)
        self.model_path = Path(self.model_path)
        if self.debug_dir:
            self.debug_dir = Path(self.debug_dir)
