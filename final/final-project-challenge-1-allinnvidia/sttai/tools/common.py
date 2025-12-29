"""Shared utilities for dataset analysis scripts."""

from __future__ import annotations

import codecs
import json
import math
import random
from pathlib import Path
from typing import Iterator, List, Sequence, Tuple, Union


SEPARATOR_CHARS = {"[", "]", ",", " ", "\n", "\r", "\t"}


def resolve_split_json(root: Union[str, Path], split: str) -> Path:
    """Return the json/jsonl path for the given split."""
    root = Path(root)
    sanitized_alias = split.replace("_sanitized", "")
    candidates = [
        root / f"{split}.json",
        root / split / f"{split}.json",
        root / f"{split}.jsonl",
        root / split / f"{split}.jsonl",
    ]
    if split == "train_sample":
        candidates.append(root / "train_sample" / "train_sample.json")
    if split.endswith("_sanitized"):
        candidates.extend(
            [
                root / f"{sanitized_alias}.json",
                root / sanitized_alias / f"{sanitized_alias}.json",
                root / f"{sanitized_alias}.jsonl",
                root / sanitized_alias / f"{sanitized_alias}.jsonl",
            ]
        )
        candidates.append(Path("output") / f"{split}.jsonl")
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not find JSON for split '{split}' under {root}")


def resolve_split_dir(root: Union[str, Path], split: str) -> Path:
    """Return the directory that holds assets for a split."""
    root = Path(root)
    candidates = [
        root / split,
        root / f"{split}_sample",
    ]
    if split.endswith("_sanitized"):
        sanitized_alias = split.replace("_sanitized", "")
        candidates.append(root / sanitized_alias)
        candidates.append(root / f"{sanitized_alias}_sample")
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not find directory for split '{split}' under {root}")


def iter_json_array(path: Union[str, Path], encoding: str = "utf-8") -> Iterator[dict]:
    """Stream objects from a JSON array without loading the full file."""
    try:
        yield from _iter_json_array_with_encoding(path, encoding)
    except UnicodeDecodeError:
        if encoding.lower() == "latin-1":
            raise
        yield from _iter_json_array_with_encoding(path, "latin-1")


def _iter_json_array_with_encoding(path: Union[str, Path], encoding: str) -> Iterator[dict]:
    decoder = json.JSONDecoder()
    path = Path(path)
    with path.open("rb") as raw:
        reader = codecs.getreader(encoding)(raw, errors="strict")
        buffer = ""
        eof = False
        while not eof:
            chunk = reader.read(1 << 18)
            if chunk:
                buffer += chunk
            else:
                eof = True
            start = 0
            while True:
                start = _skip_separators(buffer, start)
                if start < 0:
                    break
                if buffer[start] == "]":
                    return
                try:
                    obj, idx = decoder.raw_decode(buffer, start)
                except json.JSONDecodeError:
                    if eof:
                        raise
                    break
                yield obj
                start = idx
            buffer = buffer[start:] if start > 0 else buffer


def _skip_separators(buffer: str, start: int) -> int:
    """Skip whitespace, commas, and brackets."""
    length = len(buffer)
    while start < length:
        ch = buffer[start]
        if ch in SEPARATOR_CHARS:
            start += 1
            continue
        break
    if start >= length:
        return -1
    return start


def iter_jsonl(path: Union[str, Path], encoding: str = "utf-8") -> Iterator[dict]:
    """Stream objects from a JSONL file."""
    path = Path(path)
    with path.open("r", encoding=encoding) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def percentile_from_hist(hist: Sequence[int], percentile: float) -> float:
    """Return percentile value given a histogram over [0, len(hist))."""
    total = sum(hist)
    if total == 0:
        return float("nan")
    target = total * percentile / 100.0
    cumulative = 0
    for value, count in enumerate(hist):
        cumulative += count
        if cumulative >= target:
            return float(value)
    return float(len(hist) - 1)


def reservoir_sample(
    rng: random.Random,
    storage: List,
    new_item,
    seen_count: int,
    k: int,
) -> Tuple[List, int]:
    """Reservoir sampling helper."""
    seen_count += 1
    if len(storage) < k:
        storage.append(new_item)
    else:
        idx = rng.randint(0, seen_count - 1)
        if idx < k:
            storage[idx] = new_item
    return storage, seen_count
