"""Atomic stage heartbeats for long-running training and evaluation jobs."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import time
from typing import Any


class RunHeartbeat:
    """Write the latest stage atomically without affecting numerical state."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.started_monotonic = time.monotonic()
        self.sequence = 0

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def emit(self, stage: str, **details: Any) -> None:
        if self.path is None:
            return
        self.sequence += 1
        now = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
        payload = {
            "stage": str(stage),
            "sequence": self.sequence,
            "pid": os.getpid(),
            "timestamp_utc": now,
            "elapsed_seconds": round(time.monotonic() - self.started_monotonic, 3),
            **details,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.tmp.{os.getpid()}")
        temporary.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)
        print(
            f"[heartbeat] stage={stage} seq={self.sequence} "
            + " ".join(f"{key}={value}" for key, value in details.items()),
            flush=True,
        )
