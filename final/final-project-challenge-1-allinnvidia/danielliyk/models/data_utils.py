import json
import re
from typing import Dict, Generator, List, Optional


def tokenize(text: str) -> List[str]:
    """Simple tokenizer that keeps alphanumerics only."""
    if not text:
        return []
    return re.findall(r"\b\w+\b", text.lower())


def stream_json_array(path: str, max_items: Optional[int] = None) -> Generator[Dict, None, None]:
    """
    Stream a large JSON array without loading it all into memory.

    Uses a JSONDecoder with an incremental buffer, robust to long single-line arrays.
    """
    decoder = json.JSONDecoder()
    items_yielded = 0
    buf = ""
    idx = 0
    inside_array = False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        while True:
            chunk = f.read(1 << 16)  # 64KB
            if not chunk:
                break
            buf += chunk
            buf_len = len(buf)
            while True:
                # Skip whitespace and separators
                while idx < buf_len and buf[idx] in " \r\n\t,":
                    idx += 1
                if not inside_array:
                    if idx < buf_len and buf[idx] == "[":
                        inside_array = True
                        idx += 1
                        continue
                    else:
                        break
                if idx >= buf_len:
                    break
                if buf[idx] == "]":
                    return
                try:
                    obj, end = decoder.raw_decode(buf, idx)
                except json.JSONDecodeError:
                    # Need more data
                    break
                yield obj
                items_yielded += 1
                if max_items is not None and items_yielded >= max_items:
                    return
                idx = end
            # Discard consumed part to keep buffer small
            if idx > 0:
                buf = buf[idx:]
                idx = 0
            buf_len = len(buf)


def load_samples(path: str, max_items: Optional[int] = None) -> List[Dict[str, str]]:
    """Load question text and labels from an annotations file."""
    samples: List[Dict[str, str]] = []
    for item in stream_json_array(path, max_items=max_items):
        question = ""
        for turn in item.get("conversations", []):
            if turn.get("from") == "human":
                question = turn.get("value", "")
                break
        samples.append({"text": question, "label": item.get("category", "")})
    return samples
