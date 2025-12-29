from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


_PIPELINE_LOG_ENABLED = os.getenv("PIPELINE_LOG") == "1"
_LOG_PATH = Path(os.getenv("PIPELINE_LOG_PATH", "logs/pipeline.log"))


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_event(event: str, payload: Dict[str, Any] | None = None) -> None:
    if not _PIPELINE_LOG_ENABLED:
        return
    entry = {
        "timestamp": _timestamp(),
        "event": event,
        "payload": payload or {},
    }
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
