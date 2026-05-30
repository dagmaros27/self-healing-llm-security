"""Small helpers for run folders, JSON files, and event logging."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_stamp() -> str:
    """Compact UTC timestamp like '20260529T141500Z' (sorts chronologically)."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def create_run_dir(base_dir: str | Path, experiment_name: str) -> Path:
    """Create and return a fresh timestamped run folder under base_dir.

    Uses exist_ok=False so two runs never collide / overwrite each other.
    """
    run_dir = Path(base_dir) / f"{utc_stamp()}_{experiment_name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: str | Path, data: Any) -> None:
    """Write `data` as pretty-printed JSON (UTF-8)."""
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


class EventLogger:
    """Appends one JSON object per line to an events file (a simple audit log)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event_type: str, **fields: Any) -> None:
        """Append a timestamped event with arbitrary extra fields."""
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")
