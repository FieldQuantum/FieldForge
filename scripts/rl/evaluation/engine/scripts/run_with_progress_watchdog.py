#!/usr/bin/env python3
"""Run one command in its own process group with a no-progress watchdog.

Progress means either bytes emitted on stdout/stderr or an mtime change of an
optional heartbeat file.  On a stall the complete process group receives TERM,
then KILL after a grace period.  The wrapper writes an atomic current-status
JSON plus an append-only event history and exits with 124 for a stall or 125 for
a wall-time limit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time
from typing import Any


STALL_EXIT = 124
WALL_EXIT = 125
LAUNCH_EXIT = 126


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def append_jsonl(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def heartbeat_snapshot(path: Path | None) -> tuple[int | None, dict[str, Any] | None]:
    if path is None or not path.exists():
        return None, None
    try:
        mtime = path.stat().st_mtime_ns
    except FileNotFoundError:
        return None, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        payload = None
    return mtime, payload


def terminate_process_group(proc: subprocess.Popen[bytes], grace_seconds: float) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + max(0.0, grace_seconds)
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.2)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--history-file", type=Path)
    parser.add_argument("--heartbeat-file", type=Path)
    parser.add_argument(
        "--startup-grace-seconds",
        type=float,
        default=5.0,
        help="do not apply the no-progress timeout during process startup",
    )
    parser.add_argument("--stall-timeout-seconds", type=float, default=0.0)
    parser.add_argument("--wall-timeout-seconds", type=float, default=0.0)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--report-seconds", type=float, default=60.0)
    parser.add_argument("--term-grace-seconds", type=float, default=60.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        parser.error("a command is required after --")
    for name in (
        "startup_grace_seconds",
        "stall_timeout_seconds",
        "wall_timeout_seconds",
        "poll_seconds",
        "report_seconds",
        "term_grace_seconds",
    ):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    return args


def main() -> int:
    args = parse_args()
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    args.status_file.parent.mkdir(parents=True, exist_ok=True)

    start_wall = time.time()
    start_mono = time.monotonic()
    last_progress = start_mono
    last_report = start_mono
    heartbeat_mtime, heartbeat_payload = heartbeat_snapshot(args.heartbeat_file)
    termination_reason: str | None = None
    received_signal: int | None = None

    base_status: dict[str, Any] = {
        "label": args.label,
        "command": args.command,
        "pid": None,
        "process_group": None,
        "state": "STARTING",
        "start_utc": utc_now(),
        "end_utc": None,
        "elapsed_seconds": 0.0,
        "seconds_since_progress": 0.0,
        "startup_grace_seconds": args.startup_grace_seconds,
        "stall_timeout_seconds": args.stall_timeout_seconds,
        "wall_timeout_seconds": args.wall_timeout_seconds,
        "heartbeat_file": str(args.heartbeat_file) if args.heartbeat_file else None,
        "heartbeat": heartbeat_payload,
        "termination_reason": None,
        "child_exit_code": None,
        "wrapper_exit_code": None,
    }
    atomic_json(args.status_file, base_status)
    append_jsonl(args.history_file, {**base_status, "event": "START"})

    with args.log_file.open("ab", buffering=0) as log_handle:
        try:
            proc = subprocess.Popen(
                args.command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                bufsize=0,
            )
        except OSError as exc:
            elapsed = time.monotonic() - start_mono
            final_status = {
                **base_status,
                "state": "LAUNCH_FAILED",
                "end_utc": utc_now(),
                "elapsed_seconds": round(elapsed, 3),
                "termination_reason": f"launch_error:{type(exc).__name__}",
                "launch_error": str(exc),
                "wrapper_exit_code": LAUNCH_EXIT,
                "start_epoch": start_wall,
            }
            atomic_json(args.status_file, final_status)
            append_jsonl(args.history_file, {**final_status, "event": "END"})
            print(
                f"[watchdog-launch-failed] label={args.label} error={exc}",
                file=sys.stderr,
                flush=True,
            )
            return LAUNCH_EXIT
        assert proc.stdout is not None
        os.set_blocking(proc.stdout.fileno(), False)
        selector = selectors.DefaultSelector()
        selector.register(proc.stdout, selectors.EVENT_READ)
        base_status.update(
            {
                "pid": proc.pid,
                "process_group": proc.pid,
                "state": "RUNNING",
            }
        )
        atomic_json(args.status_file, base_status)

        def on_signal(signum: int, _frame: object) -> None:
            nonlocal received_signal, termination_reason
            received_signal = signum
            termination_reason = f"parent_signal_{signum}"

        previous_handlers: dict[int, Any] = {}
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, on_signal)

        try:
            while True:
                now = time.monotonic()
                for key, _ in selector.select(timeout=max(0.1, args.poll_seconds)):
                    try:
                        chunk = os.read(key.fd, 65536)
                    except BlockingIOError:
                        chunk = b""
                    if chunk:
                        last_progress = time.monotonic()
                        log_handle.write(chunk)
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()

                new_mtime, new_payload = heartbeat_snapshot(args.heartbeat_file)
                if new_mtime is not None and new_mtime != heartbeat_mtime:
                    heartbeat_mtime = new_mtime
                    heartbeat_payload = new_payload
                    last_progress = time.monotonic()

                now = time.monotonic()
                elapsed = now - start_mono
                idle = now - last_progress
                if received_signal is not None:
                    break
                # A child that completed between polls is successful even if
                # its last output/heartbeat is close to the stall boundary.
                # Checking the timeout first can misclassify normal completion
                # as STALLED when process teardown overlaps that boundary.
                if proc.poll() is not None:
                    break
                if (
                    args.stall_timeout_seconds > 0
                    and elapsed >= args.startup_grace_seconds
                    and idle >= args.stall_timeout_seconds
                ):
                    termination_reason = "no_progress_timeout"
                    break
                if args.wall_timeout_seconds > 0 and elapsed >= args.wall_timeout_seconds:
                    termination_reason = "wall_timeout"
                    break
                if args.report_seconds > 0 and now - last_report >= args.report_seconds:
                    phase = None
                    if isinstance(heartbeat_payload, dict):
                        phase = heartbeat_payload.get("stage")
                    report = (
                        f"[watchdog-alive] label={args.label} pid={proc.pid} "
                        f"elapsed={elapsed:.0f}s idle={idle:.0f}s"
                    )
                    if phase is not None:
                        report += f" stage={phase}"
                    print(report, flush=True)
                    base_status.update(
                        {
                            "state": "RUNNING",
                            "elapsed_seconds": round(elapsed, 3),
                            "seconds_since_progress": round(idle, 3),
                            "heartbeat": heartbeat_payload,
                        }
                    )
                    atomic_json(args.status_file, base_status)
                    last_report = now

            if termination_reason is not None:
                print(
                    f"[watchdog-terminate] label={args.label} pid={proc.pid} "
                    f"reason={termination_reason}",
                    flush=True,
                )
                terminate_process_group(proc, args.term_grace_seconds)

            child_exit = proc.wait()
            while True:
                try:
                    chunk = os.read(proc.stdout.fileno(), 65536)
                except BlockingIOError:
                    break
                if not chunk:
                    break
                log_handle.write(chunk)
                sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
        finally:
            selector.close()
            for signum, previous in previous_handlers.items():
                signal.signal(signum, previous)

    elapsed = time.monotonic() - start_mono
    if termination_reason == "no_progress_timeout":
        wrapper_exit = STALL_EXIT
        final_state = "STALLED"
    elif termination_reason == "wall_timeout":
        wrapper_exit = WALL_EXIT
        final_state = "TIMED_OUT"
    elif received_signal is not None:
        wrapper_exit = 128 + received_signal
        final_state = "INTERRUPTED"
    else:
        wrapper_exit = int(child_exit)
        final_state = "SUCCEEDED" if child_exit == 0 else "FAILED"

    final_status = {
        **base_status,
        "state": final_state,
        "end_utc": utc_now(),
        "elapsed_seconds": round(elapsed, 3),
        "seconds_since_progress": round(time.monotonic() - last_progress, 3),
        "heartbeat": heartbeat_payload,
        "termination_reason": termination_reason,
        "child_exit_code": int(child_exit),
        "wrapper_exit_code": wrapper_exit,
        "start_epoch": start_wall,
    }
    atomic_json(args.status_file, final_status)
    append_jsonl(args.history_file, {**final_status, "event": "END"})
    print(
        f"[watchdog-end] label={args.label} state={final_state} "
        f"child_exit={child_exit} wrapper_exit={wrapper_exit} elapsed={elapsed:.1f}s",
        flush=True,
    )
    return wrapper_exit


if __name__ == "__main__":
    raise SystemExit(main())
