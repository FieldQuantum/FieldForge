from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def init_wandb(
    project: str,
    config: dict[str, Any] | None = None,
    name: str | None = None,
    entity: str | None = None,
    group: str | None = None,
    tags: list[str] | None = None,
    notes: str | None = None,
    mode: str | None = None,
    enabled: bool = True,
):
    if not enabled:
        return None
    import wandb

    return wandb.init(
        project=project,
        config=config or {},
        name=name,
        entity=entity,
        group=group,
        tags=tags,
        notes=notes,
        mode=mode,
    )


def log_metrics(metrics: dict[str, Any], step: int | None = None, enabled: bool = True) -> None:
    if not enabled:
        return
    import wandb

    wandb.log(metrics, step=step)


class _Tee:
    """Send writes to both the original stream and the log file, replacing bash's ``2>&1 | tee -a``."""

    def __init__(self, stream, handle):
        self._stream, self._handle = stream, handle

    def write(self, data: str) -> int:
        self._handle.write(data)
        self._handle.flush()
        return self._stream.write(data)

    def flush(self) -> None:
        self._handle.flush()
        self._stream.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    def fileno(self) -> int:
        # C-level writers such as faulthandler.enable() (called when
        # datasets/preprocessing_utils is imported) want the file descriptor of the
        # original stream; without this method, the first training run on uncached data
        # (on-the-fly MP20Tokens preprocessing) raises AttributeError after the Tee is
        # installed.
        return self._stream.fileno()


def setup_file_logging(output_dir: str | Path, filename: str = "train.log") -> None:
    """Also write stdout/stderr to disk at ``<output_dir>/<filename>``.

    Called on rank 0 only; repeated calls are idempotent (if ``sys.stdout`` is already a
    ``_Tee`` it returns directly without wrapping another layer). Append mode (``"a"``):
    matches the resume-training semantics of bash ``tee -a`` -- an auto-resume does not
    truncate the old log.
    """
    if isinstance(sys.stdout, _Tee):
        return
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    handle = open(path / filename, "a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.stdout, handle)
    sys.stderr = _Tee(sys.stderr, handle)
