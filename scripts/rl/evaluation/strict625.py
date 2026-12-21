#!/usr/bin/env python3
"""Stable public entrypoint for the exact-625 MACE/LeMatBench transaction."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

from _common import ENGINE_ROOT, display_command, execute, merged_environment
from result_validation import (
    ResultValidationError,
    atomic_write_json,
    cif_content_fingerprint,
    parse_mace_result,
    read_env_file,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


def candidate_labels(manifest: Path | None, specifications: list[str]) -> list[str]:
    labels: list[str] = []
    if manifest is not None:
        for line in manifest.read_text().splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split("\t")
            if fields[0] == "label":
                continue
            if len(fields) < 2:
                raise ResultValidationError(f"malformed manifest line: {line}")
            checkpoint = Path(fields[1])
            if not checkpoint.is_absolute():
                checkpoint = REPO_ROOT / checkpoint
            if not checkpoint.is_file():
                raise ResultValidationError(f"missing manifest checkpoint: {checkpoint}")
            labels.append(fields[0])
    labels.extend(item.split("=", 1)[0] for item in specifications)
    if not labels or len(labels) != len(set(labels)):
        raise ResultValidationError("candidate labels must be nonempty and unique")
    return labels


def validate_transaction(
    pipeline_root: Path,
    labels: list[str],
    minimum_coverage: float,
) -> dict[str, object]:
    candidates: dict[str, object] = {}
    for label in labels:
        root = pipeline_root / label
        cif_dir = root / "cifs_625"
        cif_count = sum(1 for path in cif_dir.glob("*.cif") if path.is_file())
        if cif_count != 625:
            raise ResultValidationError(f"{label}: expected 625 CIFs, found {cif_count}")
        acceptance = read_env_file(root / "accepted_mace_result.env")
        if not acceptance.get("signature") or not acceptance.get("cif_fingerprint"):
            raise ResultValidationError(f"{label}: incomplete accepted result binding")
        if not acceptance.get("result"):
            raise ResultValidationError(f"{label}: accepted result path is missing")
        input_signature = root / "input_signature.txt"
        if not input_signature.is_file():
            raise ResultValidationError(f"{label}: input signature is missing")
        actual_cif_fingerprint = cif_content_fingerprint(cif_dir)
        if acceptance["cif_fingerprint"] != actual_cif_fingerprint:
            raise ResultValidationError(f"{label}: CIF fingerprint does not match acceptance")
        signature_payload = (
            input_signature.read_text().rstrip("\n")
            + f"\ncif_fingerprint={actual_cif_fingerprint}"
            + "\nbenchmark_config=comprehensive_mace_hull_prerelaxed_cuda\n"
        )
        expected_accepted_signature = hashlib.sha256(signature_payload.encode()).hexdigest()
        if acceptance["signature"] != expected_accepted_signature:
            raise ResultValidationError(f"{label}: stale or mismatched accepted result signature")
        metrics = parse_mace_result(
            Path(acceptance["result"]),
            expected_total=625,
            minimum_coverage=minimum_coverage,
        )
        metrics.update(
            {
                "cif_count": cif_count,
                "input_signature": str(input_signature),
                "accepted_signature": acceptance["signature"],
                "cif_fingerprint": acceptance["cif_fingerprint"],
            }
        )
        candidates[label] = metrics
    return {
        "schema_version": 1,
        "protocol": "strict625",
        "pipeline_root": str(pipeline_root),
        "candidates": candidates,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--candidate", action="append", default=[], metavar="LABEL=CHECKPOINT")
    parser.add_argument("--gpus", default=os.environ.get("GPU_LIST", "0"))
    parser.add_argument("--pipeline-root", type=Path)
    parser.add_argument("--sample-seed", type=int, default=21793)
    parser.add_argument("--aa-coords", type=float, default=4.0)
    parser.add_argument("--aa-lattice", type=float, default=0.0)
    parser.add_argument("--rf-steps", type=int, default=150)
    parser.add_argument("--min-mace-coverage", type=float, default=0.8)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--completion-marker", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.manifest is not None and not args.manifest.is_file():
        parser.error(f"manifest does not exist: {args.manifest}")
    for candidate in args.candidate:
        if "=" not in candidate:
            parser.error(f"candidate must be LABEL=CHECKPOINT: {candidate}")
        checkpoint = Path(candidate.split("=", 1)[1])
        if not checkpoint.is_file():
            parser.error(f"checkpoint does not exist: {checkpoint}")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")
    try:
        labels = candidate_labels(args.manifest, args.candidate)
    except ResultValidationError as error:
        parser.error(str(error))

    pipeline_root = (
        args.pipeline_root.resolve()
        if args.pipeline_root
        else REPO_ROOT / "outputs" / f"lemat625_mace_seed{args.sample_seed}"
    )

    script = ENGINE_ROOT / "bash/run_single_seed625_mace_batch.sh"
    command = ["bash", str(script)]
    if args.manifest is not None:
        command.append(str(args.manifest.resolve()))
    command.extend(args.candidate)
    environment = merged_environment(
        {
            "PROJECT_ROOT": REPO_ROOT,
            "GPU_LIST": args.gpus,
            "PIPELINE_ROOT": pipeline_root,
            "SAMPLE_SEED": args.sample_seed,
            "RF_AA_COORDS": args.aa_coords,
            "RF_AA_LATTICE": args.aa_lattice,
            "RF_NUM_STEPS": args.rf_steps,
            "MIN_MACE_COVERAGE": args.min_mace_coverage,
            "STAGE_MAX_ATTEMPTS": args.max_attempts,
            "CONTINUE_ON_ERROR": int(args.continue_on_error),
            "FAIL_ON_CANDIDATE_ERROR": int(not args.continue_on_error),
        }
    )
    if args.dry_run:
        print(display_command(command, environment))
        print(f"[dry-run] strict validation labels={','.join(labels)} root={pipeline_root}")
        print("[dry-run] validated inputs; no pipeline output was created")
        return 0
    status = execute(command, environment)
    if status != 0:
        return status
    try:
        validation = validate_transaction(pipeline_root, labels, args.min_mace_coverage)
    except ResultValidationError as error:
        print(f"[strict625-invalid] {error}")
        return 1
    validation_path = pipeline_root / "strict_validation.json"
    atomic_write_json(validation_path, validation)
    if args.completion_marker:
        marker = args.completion_marker.resolve()
        atomic_write_json(marker, validation)
        print(f"[strict625-complete] marker={marker}")
    print(f"[strict625-validated] {validation_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
