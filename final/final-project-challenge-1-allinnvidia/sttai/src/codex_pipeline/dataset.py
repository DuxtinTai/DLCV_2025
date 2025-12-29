from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Iterable, List, Optional

from tools.common import iter_json_array, iter_jsonl, resolve_split_dir, resolve_split_json


@dataclass
class Sample:
    sample_id: str
    image_name: str
    category: str
    question: str
    rles: List[dict]
    normalized_answer: Optional[str]
    freeform_answer: Optional[str]
    raw_entry: dict
    base_dir: Path | None = None

    @property
    def rgb_path(self) -> Path:
        assert self.base_dir is not None
        return self.base_dir / "images" / self.image_name

    @property
    def depth_path(self) -> Path:
        assert self.base_dir is not None
        depth_name = self.image_name.replace(".png", "_depth.png")
        return self.base_dir / "depths" / depth_name

    def with_base_dir(self, base_dir: Path) -> "Sample":
        self.base_dir = base_dir
        return self


def iter_samples(
    root: Path,
    split: str,
    max_samples: Optional[int] = None,
) -> Generator[Sample, None, None]:
    json_path = resolve_split_json(root, split)
    split_dir = resolve_split_dir(root, split)
    count = 0
    if json_path.suffix == ".jsonl":
        entry_iter = iter_jsonl(json_path)
    else:
        entry_iter = iter_json_array(json_path)
    for entry in entry_iter:
        sample = Sample(
            sample_id=entry["id"],
            image_name=entry["image"],
            category=entry.get("category", "unknown"),
            question=_extract_question(entry),
            rles=entry.get("rle", []),
            normalized_answer=str(entry.get("normalized_answer"))
            if entry.get("normalized_answer") is not None
            else None,
            freeform_answer=entry.get("freeform_answer"),
            raw_entry=entry,
        ).with_base_dir(Path(split_dir))
        yield sample
        count += 1
        if max_samples is not None and count >= max_samples:
            break


def _extract_question(entry: dict) -> str:
    conversations = entry.get("conversations", [])
    if not conversations:
        return ""
    question = conversations[0].get("value", "")
    return question.replace("<image>", "").strip()
