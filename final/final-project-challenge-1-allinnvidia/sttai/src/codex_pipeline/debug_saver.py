from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from PIL import Image

from .config import RunConfig
from .normalizer import NormalizedResult


class DebugSaver:
    def __init__(self, config: RunConfig):
        self.config = config
        self.root: Optional[Path] = config.debug_dir
        self.max_save = max(0, config.debug_save_k)
        self.save_on_fail = config.debug_save_on_fail
        self.save_images = config.debug_save_images
        self.saved = 0
        self.enabled = self.root is not None and (
            self.max_save > 0 or self.save_on_fail
        )
        if self.enabled and self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)

    def maybe_save(
        self,
        sample,
        region_lines: str,
        prompt: str,
        raw_output: str,
        normalized: NormalizedResult,
        depth_stats: dict,
        is_correct: bool,
        fail: bool,
        rgb_image: Image.Image,
        depth_image: Image.Image,
        stage_payloads: Optional[dict] = None,
    ) -> None:
        if not self.enabled or self.root is None:
            return
        if not self._can_save(fail):
            return
        sample_dir = self.root / sample.sample_id
        if sample_dir.exists():
            return
        sample_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "sample_id": sample.sample_id,
            "task_type": sample.category,
            "depth_stats": depth_stats,
            "max_new_tokens": self.config.max_new_tokens,
            "parse_status": normalized.parse_status,
            "extracted_from": normalized.extracted_from,
            "is_correct": is_correct,
            "fail_reason": "parse" if fail else "",
        }
        (sample_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        table_text = region_lines if region_lines.endswith("\n") else region_lines + "\n"
        (sample_dir / "region_table.txt").write_text(table_text, encoding="utf-8")
        (sample_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        (sample_dir / "raw_output.txt").write_text(raw_output, encoding="utf-8")
        (sample_dir / "normalized.json").write_text(
            json.dumps(normalized.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if stage_payloads:
            (sample_dir / "stages.json").write_text(
                json.dumps(stage_payloads, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if self.save_images:
            rgb_path = sample_dir / "rgb.png"
            depth_path = sample_dir / "depth.png"
            rgb_image.save(rgb_path)
            depth_image.save(depth_path)
        self.saved += 1

    def _can_save(self, is_fail: bool) -> bool:
        if self.max_save <= 0:
            return False
        if self.saved >= self.max_save:
            return False
        if self.save_on_fail and not is_fail:
            return False
        return True
