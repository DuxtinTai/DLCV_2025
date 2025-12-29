from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional


@dataclass
class NormalizedResult:
    normalized_answer: str
    task_type: str
    raw_json: Optional[Dict[str, Any]]
    parse_status: str
    extracted_from: str

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return data


JSON_PATTERN = re.compile(r"\{.*\}", re.DOTALL)
ANSWER_LINE = re.compile(r"^ANSWER\s*=\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
USED_REGIONS_LINE = re.compile(
    r"^USED_REGIONS\s*=\s*\[\s*([^\]]*)\s*\]\s*$",
    re.IGNORECASE | re.MULTILINE,
)
TASK_TYPE_LINE = re.compile(r"^TASK_TYPE\s*=\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
NOTES_LINE = re.compile(r"^NOTES\s*=\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
CHECK_LINE = re.compile(r"^CHECK\s*=\s*(accept|corrected)\s*$", re.IGNORECASE | re.MULTILINE)
ANSWER_PATTERN = re.compile(
    r"(?:normalized_answer|answer|draft_answer)\s*[:=]\s*([^\n]+)",
    re.IGNORECASE,
)
INT_PATTERN = re.compile(r"(-?\d+)")
FLOAT_PATTERN = re.compile(r"(-?\d+(?:\.\d+)?)")
CHOICES = {
    "left_right": {"left", "right"},
}
FALLBACKS = {
    "left_right": "left",
    "count": "0",
    "mcq": "0",
    "distance": "0.00",
}


def normalize_output(raw_text: str, task_type: str) -> NormalizedResult:
    task_type = task_type or "unknown"
    json_block = _extract_json(raw_text)
    json_failed = False
    if json_block:
        try:
            payload = json.loads(json_block)
            answer = payload.get("normalized_answer")
            clean = _validate_answer(str(answer), task_type)
            if clean is not None:
                return NormalizedResult(
                    normalized_answer=clean,
                    task_type=task_type,
                    raw_json=payload,
                    parse_status="json_ok",
                    extracted_from="json_field",
                )
        except json.JSONDecodeError:
            json_failed = True
    answer = _regex_extract(raw_text, task_type)
    if answer is not None:
        status = "json_bad" if json_failed else "regex_ok"
        return NormalizedResult(
            normalized_answer=answer,
            task_type=task_type,
            raw_json=None,
            parse_status=status,
            extracted_from="regex",
        )
    fallback = FALLBACKS.get(task_type, "0")
    status = "regex_fail" if not json_failed else "json_bad"
    return NormalizedResult(
        normalized_answer=fallback,
        task_type=task_type,
        raw_json=None,
        parse_status=status,
        extracted_from="fallback",
    )


def _extract_json(text: str) -> Optional[str]:
    match = JSON_PATTERN.search(text)
    if match:
        return match.group(0)
    return None


def _validate_answer(answer: str, task_type: str) -> Optional[str]:
    answer = answer.strip().strip('"')
    if task_type == "left_right":
        if answer.lower() in CHOICES["left_right"]:
            return answer.lower()
        return None
    if task_type in {"count", "mcq"}:
        if answer.isdigit() or (answer.startswith("-") and answer[1:].isdigit()):
            value = str(int(answer))
            if task_type == "mcq" and int(value) < 0:
                return None
            if task_type == "count" and int(value) < 0:
                return None
            return value
        return None
    if task_type == "distance":
        try:
            value = float(answer)
            if value < 0:
                return None
            return f"{value:.2f}"
        except ValueError:
            return None
    if answer:
        return answer
    return None


def _extract_answer_line(text: str) -> Optional[str]:
    match = ANSWER_LINE.search(text)
    if match:
        return match.group(1).strip()
    match = ANSWER_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    return None


def extract_used_regions(text: str) -> List[int]:
    match = USED_REGIONS_LINE.search(text)
    if not match:
        return []
    values = match.group(1).strip()
    if not values:
        return []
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


def extract_task_type(text: str) -> Optional[str]:
    match = TASK_TYPE_LINE.search(text)
    if not match:
        return None
    return match.group(1).strip().lower()


def extract_notes(text: str) -> Optional[str]:
    match = NOTES_LINE.search(text)
    if not match:
        return None
    return match.group(1).strip()


def extract_check(text: str) -> Optional[str]:
    match = CHECK_LINE.search(text)
    if not match:
        return None
    return match.group(1).strip().lower()


def _regex_extract(text: str, task_type: str) -> Optional[str]:
    answer_line = _extract_answer_line(text)
    if answer_line:
        answer = _regex_extract_from_text(answer_line, task_type)
        if answer is not None:
            return answer
    return _regex_extract_from_text(text, task_type)


def _regex_extract_from_text(text: str, task_type: str) -> Optional[str]:
    text_lower = text.lower()
    if task_type == "left_right":
        if "left" in text_lower:
            return "left"
        if "right" in text_lower:
            return "right"
        return None
    if task_type in {"count", "mcq"}:
        match = INT_PATTERN.search(text)
        if match:
            value = int(match.group(1))
            if value < 0:
                return None
            return str(value)
        return None
    if task_type == "distance":
        match = FLOAT_PATTERN.search(text)
        if match:
            value = float(match.group(1))
            if value < 0:
                return None
            return f"{value:.2f}"
        return None
    return None
