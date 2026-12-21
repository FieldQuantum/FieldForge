#!/usr/bin/env python3
"""Run manifest-defined candidates as isolated per-GPU transactions."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
WATCHDOG = REPO_ROOT / "scripts/rl/evaluation/engine/scripts/run_with_progress_watchdog.py"
PYTHON = Path(os.environ.get("PYTHON_BIN", sys.executable))
HISTORY_LOCK = threading.Lock()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def format_value(value: str, context: dict[str, str]) -> str:
    return value.format(**context)


def prepare_candidate(raw: dict[str, Any], context: dict[str, str]) -> dict[str, Any]:
    candidate = dict(raw)
    candidate["command"] = [format_value(str(item), context) for item in raw["command"]]
    candidate["env"] = {
        key: format_value(str(value), context) for key, value in raw.get("env", {}).items()
    }
    if raw.get("completion_marker"):
        candidate["completion_marker"] = format_value(raw["completion_marker"], context)
    return candidate


def append_history(path: Path, record: dict[str, Any]) -> None:
    with HISTORY_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def run_queue(
    gpu: str,
    candidates: list[dict[str, Any]],
    campaign_root: Path,
    defaults: dict[str, Any],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    lock_path = Path(f"/tmp/fieldforge_gpu{gpu}.lock")
    lock_handle = lock_path.open("a+")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return [{"id": item["id"], "gpu": gpu, "state": "GPU_LOCKED"} for item in candidates]

    try:
        for candidate in candidates:
            candidate_id = candidate["id"]
            candidate_root = campaign_root / "candidates" / candidate_id
            marker = Path(candidate.get("completion_marker", candidate_root / "GROUP_COMPLETE"))
            if not marker.is_absolute():
                marker = REPO_ROOT / marker
            if marker.is_file():
                result = {"id": candidate_id, "gpu": gpu, "state": "REUSED_COMPLETE"}
                results.append(result)
                append_history(campaign_root / "history.jsonl", result)
                continue

            watchdog_root = candidate_root / "watchdog"
            watchdog_root.mkdir(parents=True, exist_ok=True)
            attempts = int(candidate.get("max_attempts", defaults.get("max_attempts", 2)))
            stall_timeout = int(
                candidate.get("stall_timeout_seconds", defaults.get("stall_timeout_seconds", 1800))
            )
            wall_timeout = int(
                candidate.get("wall_timeout_seconds", defaults.get("wall_timeout_seconds", 0))
            )
            child_environment = os.environ.copy()
            child_environment.update(candidate.get("env", {}))
            # Keep temporary files inside the isolated candidate transaction by
            # default.  A shared ``/tmp/fieldforge/<uid>`` parent may have been
            # created with incompatible ownership on multi-user compute hosts.
            temporary_root = child_environment.get("TMPDIR", str(candidate_root / "tmp"))
            Path(temporary_root).mkdir(parents=True, exist_ok=True)
            child_environment.update(
                {
                    "FIELDFORGE_ASSIGNED_GPU": gpu,
                    "CUDA_VISIBLE_DEVICES": gpu,
                    "GPU": gpu,
                    "GPU_LIST": gpu,
                    "TMPDIR": temporary_root,
                }
            )
            status = 1
            for attempt in range(1, attempts + 1):
                command = [
                    str(PYTHON),
                    str(WATCHDOG),
                    "--label",
                    f"{candidate_id}:attempt{attempt}",
                    "--log-file",
                    str(watchdog_root / "candidate.log"),
                    "--status-file",
                    str(watchdog_root / f"attempt{attempt}.json"),
                    "--history-file",
                    str(watchdog_root / "history.jsonl"),
                    "--stall-timeout-seconds",
                    str(stall_timeout),
                    "--wall-timeout-seconds",
                    str(wall_timeout),
                    "--term-grace-seconds",
                    "60",
                    "--",
                    *candidate["command"],
                ]
                status = subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    env=child_environment,
                    check=False,
                ).returncode
                if status == 0 and marker.is_file():
                    break
            if status == 0 and marker.is_file():
                state = "COMPLETE"
            elif status == 124:
                state = "STALLED"
            elif status == 125:
                state = "TIMED_OUT"
            elif status == 0:
                state = "SOFT_FAILED"
            else:
                state = "FAILED"
            result = {
                "id": candidate_id,
                "gpu": gpu,
                "state": state,
                "exit_code": status,
                "completion_marker": str(marker),
            }
            atomic_json(candidate_root / "transaction.json", result)
            append_history(campaign_root / "history.jsonl", result)
            results.append(result)
    finally:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        lock_handle.close()
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--phase", choices=("all", "train", "eval"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.config.is_file():
        parser.error(f"missing config: {args.config}")

    payload = yaml.safe_load(args.config.read_text())
    if payload.get("schema_version") != 1:
        parser.error("campaign schema_version must be 1")
    gpus = [item for item in args.gpus.replace(",", " ").split() if item]
    if not gpus or len(set(gpus)) != len(gpus):
        parser.error("--gpus must contain distinct GPU identifiers")
    artifact_root = Path(payload.get("artifact_root", REPO_ROOT / "outputs/campaigns"))
    if not artifact_root.is_absolute():
        artifact_root = REPO_ROOT / artifact_root
    campaign_root = artifact_root / f"{payload['name']}_{args.tag}"
    context = {
        "repo_root": str(REPO_ROOT),
        "artifact_root": str(artifact_root),
        "campaign_root": str(campaign_root),
        "tag": args.tag,
        "python": str(PYTHON),
    }
    selected = []
    identifiers: set[str] = set()
    for raw in payload.get("candidates", []):
        if raw["id"] in identifiers:
            parser.error(f"duplicate candidate id: {raw['id']}")
        identifiers.add(raw["id"])
        phase = raw.get("phase", "all")
        if args.phase != "all" and phase not in ("all", args.phase):
            continue
        selected.append(prepare_candidate(raw, context))
    if not selected:
        parser.error("campaign has no candidates for the selected phase")

    queues: dict[str, list[dict[str, Any]]] = {gpu: [] for gpu in gpus}
    for index, candidate in enumerate(selected):
        queue_index = int(candidate.get("queue", index % len(gpus)))
        queues[gpus[queue_index % len(gpus)]].append(candidate)
    if args.dry_run:
        for gpu, queue in queues.items():
            for candidate in queue:
                command = " ".join(shlex.quote(item) for item in candidate["command"])
                print(f"[preflight] gpu={gpu} id={candidate['id']} command={command}")
        print("[dry-run] no process, output directory, lock or completion marker was created")
        return 0

    campaign_root.mkdir(parents=True, exist_ok=True)
    atomic_json(campaign_root / "campaign.json", {"config": str(args.config), "tag": args.tag})
    defaults = payload.get("defaults", {})
    all_results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = [
            executor.submit(run_queue, gpu, queue, campaign_root, defaults)
            for gpu, queue in queues.items()
            if queue
        ]
        for future in futures:
            all_results.extend(future.result())
    atomic_json(campaign_root / "summary.json", all_results)
    return 0 if all(item["state"] in {"COMPLETE", "REUSED_COMPLETE"} for item in all_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
