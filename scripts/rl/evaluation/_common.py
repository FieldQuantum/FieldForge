"""Shared helpers for repository-owned evaluation entrypoints."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[3]
ENGINE_ROOT = Path(__file__).resolve().parent / "engine"


def merged_environment(values: Mapping[str, object]) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "PROJECT_ROOT": str(REPO_ROOT),
            "ROOT": str(REPO_ROOT),
            "FIELDFORGE_EVAL_COMMON_ROOT": str(ENGINE_ROOT),
            # Keep the caller's interpreter (the one running this entrypoint); a
            # source snapshot has no .venv of its own.
            "PYTHON_BIN": environment.get("PYTHON_BIN") or sys.executable,
            "TMPDIR": environment.get("TMPDIR", "/tmp"),
        }
    )
    environment.update({key: str(value) for key, value in values.items() if value is not None})
    return environment


def display_command(command: Sequence[str], environment: Mapping[str, str]) -> str:
    keys = sorted(
        key
        for key in environment
        if key.startswith(("PROJECT_", "FIELDFORGE_", "GPU_", "PIPELINE_", "CKPT", "RUN_", "MIX_", "RF_", "SAMPLE_", "LEM_", "DRY_"))
    )
    prefix = " ".join(f"{key}={shlex.quote(environment[key])}" for key in keys)
    rendered = " ".join(shlex.quote(part) for part in command)
    return f"{prefix} {rendered}".strip()


def execute(command: Sequence[str], environment: Mapping[str, str]) -> int:
    return subprocess.run(command, cwd=REPO_ROOT, env=dict(environment), check=False).returncode
