from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fieldforge.core.datasets.mp20_tokens import decode_Y1, tokens_to_structure, VZ
from fieldforge.core.metrics.crystal import chemical_symbols


def volume_from_lengths_angles(lengths: np.ndarray, angles_deg: np.ndarray) -> float:
    a, b, c = lengths.tolist()
    alpha, beta, gamma = np.deg2rad(angles_deg.tolist())
    cos_a = float(np.cos(alpha))
    cos_b = float(np.cos(beta))
    cos_c = float(np.cos(gamma))
    term = 1.0 + 2.0 * cos_a * cos_b * cos_c - cos_a**2 - cos_b**2 - cos_c**2
    term = max(term, 0.0)
    return float(a * b * c * np.sqrt(term))


def collect_structure_stats(
    items: list[dict[str, Any]],
    *,
    invalid_log_path: str | Path | None = None,
    invalid_summary: dict[str, Any] | None = None,
    max_invalid_logs: int = 25,
) -> dict[str, np.ndarray]:
    elem_list: list[int] = []
    lengths_list: list[np.ndarray] = []
    angles_list: list[np.ndarray] = []
    volumes_list: list[float] = []
    vol_per_atom_list: list[float] = []
    min_dists: list[float] = []
    num_atoms_list: list[int] = []

    invalid_entries: list[dict[str, Any]] = []
    invalid_count = 0
    reason_counts: dict[str, int] = {}

    def log_invalid(
        idx: int,
        reason: str,
        *,
        num_atoms: int | None = None,
        lengths: np.ndarray | None = None,
        angles: np.ndarray | None = None,
    ) -> None:
        nonlocal invalid_count
        invalid_count += 1
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if invalid_log_path is None or len(invalid_entries) >= max_invalid_logs:
            return
        entry: dict[str, Any] = {"index": idx, "reason": reason}
        if num_atoms is not None:
            entry["num_atoms"] = num_atoms
        if lengths is not None:
            entry["lengths"] = [float(x) for x in lengths.tolist()]
        if angles is not None:
            entry["angles"] = [float(x) for x in angles.tolist()]
        invalid_entries.append(entry)

    for idx, item in enumerate(items):
        a0 = item["A0"]
        pad_mask = item["pad_mask"]
        if torch.is_tensor(a0):
            a0 = a0.detach().cpu().numpy()
        if torch.is_tensor(pad_mask):
            pad_mask = pad_mask.detach().cpu().numpy()
        mask = ~pad_mask.astype(bool)
        num_atoms = int(mask.sum())

        lengths, angles = decode_Y1(item["Y1"])
        if not np.all(np.isfinite(lengths)) or not np.all(np.isfinite(angles)):
            log_invalid(
                idx,
                "non_finite_lattice",
                num_atoms=num_atoms,
                lengths=lengths,
                angles=angles,
            )
            continue
        if (lengths <= 0).any():
            log_invalid(
                idx,
                "non_positive_length",
                num_atoms=num_atoms,
                lengths=lengths,
                angles=angles,
            )
            continue
        if (angles <= 0).any() or (angles >= 180.0).any():
            log_invalid(
                idx,
                "invalid_angle",
                num_atoms=num_atoms,
                lengths=lengths,
                angles=angles,
            )
            continue
        volume = volume_from_lengths_angles(lengths, angles)
        if not np.isfinite(volume) or volume <= 0.0:
            log_invalid(
                idx,
                "non_positive_volume",
                num_atoms=num_atoms,
                lengths=lengths,
                angles=angles,
            )
            continue

        try:
            struct = tokens_to_structure(item)
        except Exception as exc:
            log_invalid(
                idx,
                f"tokens_to_structure_error: {exc.__class__.__name__}",
                num_atoms=num_atoms,
                lengths=lengths,
                angles=angles,
            )
            continue
        if struct is not None and len(struct) > 1:
            try:
                dist = struct.distance_matrix
                tri = dist[np.triu_indices(dist.shape[0], k=1)]
                if tri.size:
                    min_dists.append(float(tri.min()))
            except Exception as exc:
                log_invalid(
                    idx,
                    f"distance_matrix_error: {exc.__class__.__name__}",
                    num_atoms=num_atoms,
                    lengths=lengths,
                    angles=angles,
                )
                continue

        num_atoms_list.append(num_atoms)
        elements = a0[mask]
        elements = elements[elements > 0]
        elem_list.extend([int(z) for z in elements.tolist()])
        lengths_list.append(lengths)
        angles_list.append(angles)
        volumes_list.append(volume)
        if num_atoms > 0:
            vol_per_atom_list.append(volume / float(num_atoms))

    if invalid_log_path is not None and invalid_count > 0:
        path = Path(invalid_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "invalid_count": invalid_count,
            "logged_count": len(invalid_entries),
            "max_invalid_logs": max_invalid_logs,
            "invalid_samples": invalid_entries,
        }
        path.write_text(json.dumps(payload, indent=2))
    if invalid_summary is not None:
        invalid_summary["invalid_total"] = invalid_count
        invalid_summary["invalid_reasons"] = dict(reason_counts)

    stats = {
        "elements": np.array(elem_list, dtype=np.int64),
        "lengths": np.vstack(lengths_list) if lengths_list else np.zeros((0, 3)),
        "angles": np.vstack(angles_list) if angles_list else np.zeros((0, 3)),
        "volumes": np.array(volumes_list, dtype=np.float32),
        "volumes_per_atom": np.array(vol_per_atom_list, dtype=np.float32),
        "min_dists": np.array(min_dists, dtype=np.float32),
        "num_atoms": np.array(num_atoms_list, dtype=np.int64),
    }
    return stats


def plot_sample_vs_ref_stats(
    *,
    tag: str,
    sample_stats: dict[str, np.ndarray],
    ref_stats: dict[str, np.ndarray],
    step: int,
    enabled: bool,
) -> None:
    if not enabled:
        return
    import matplotlib.pyplot as plt
    import wandb

    fig, axes = plt.subplots(2, 3, figsize=(20, 10), dpi=120)
    axes = axes.reshape(-1)

    # Elements bar chart (by atomic number).
    ref_counts = np.bincount(ref_stats["elements"], minlength=VZ + 1)[1 : VZ + 1]
    samp_counts = np.bincount(sample_stats["elements"], minlength=VZ + 1)[1 : VZ + 1]
    labels = chemical_symbols[1 : VZ + 1]
    ref_vals = ref_counts.astype(np.float32)
    samp_vals = samp_counts.astype(np.float32)
    if ref_vals.sum() > 0:
        ref_vals /= ref_vals.sum()
    if samp_vals.sum() > 0:
        samp_vals /= samp_vals.sum()
    x = np.arange(len(labels))
    width = 0.4
    ax = axes[0]
    ax.bar(x - width / 2, ref_vals, width, label="ref", alpha=0.7)
    ax.bar(x + width / 2, samp_vals, width, label="sample", alpha=0.7)
    ax.set_title("Element distribution")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, ha="center", fontsize=7)
    ax.legend()

    # Lengths histogram.
    ax = axes[1]
    ref_len = ref_stats["lengths"].reshape(-1)
    samp_len = sample_stats["lengths"].reshape(-1)
    if ref_len.size and samp_len.size:
        bins = np.linspace(
            min(ref_len.min(), samp_len.min()),
            max(ref_len.max(), samp_len.max()),
            40,
        )
        ax.hist(ref_len, bins=bins, density=True, alpha=0.5, label="ref")
        ax.hist(samp_len, bins=bins, density=True, alpha=0.5, label="sample")
    ax.set_title("Lattice lengths")
    ax.legend()

    # Angles histogram.
    ax = axes[2]
    ref_ang = ref_stats["angles"].reshape(-1)
    samp_ang = sample_stats["angles"].reshape(-1)
    if ref_ang.size and samp_ang.size:
        bins = np.linspace(0.0, 180.0, 40)
        ax.hist(ref_ang, bins=bins, density=True, alpha=0.5, label="ref")
        ax.hist(samp_ang, bins=bins, density=True, alpha=0.5, label="sample")
    ax.set_title("Lattice angles (deg)")
    ax.legend()

    # Volume per atom histogram.
    ax = axes[3]
    ref_vol = ref_stats["volumes_per_atom"]
    samp_vol = sample_stats["volumes_per_atom"]
    if ref_vol.size and samp_vol.size:
        vmin = float(min(ref_vol.min(), samp_vol.min()))
        vmax = float(max(ref_vol.max(), samp_vol.max()))
        if vmin == vmax:
            vmin -= 1e-3
            vmax += 1e-3
        bins = np.linspace(vmin, vmax, 40)
        ax.hist(ref_vol, bins=bins, density=True, alpha=0.5, label="ref")
        ax.hist(samp_vol, bins=bins, density=True, alpha=0.5, label="sample")
    ax.set_title("Volume per atom")
    ax.legend()

    # Min distance histogram.
    ax = axes[4]
    ref_md = ref_stats["min_dists"]
    samp_md = sample_stats["min_dists"]
    if ref_md.size and samp_md.size:
        bins = np.linspace(
            min(ref_md.min(), samp_md.min()),
            max(ref_md.max(), samp_md.max()),
            40,
        )
        ax.hist(ref_md, bins=bins, density=True, alpha=0.5, label="ref")
        ax.hist(samp_md, bins=bins, density=True, alpha=0.5, label="sample")
    ax.set_title("Min pairwise distance")
    ax.legend()

    # Atoms per structure histogram.
    ax = axes[5]
    ref_n = ref_stats["num_atoms"]
    samp_n = sample_stats["num_atoms"]
    if ref_n.size and samp_n.size:
        nmax = int(max(ref_n.max(), samp_n.max()))
        edges = np.arange(0.5, nmax + 1.5, 1.0)
        ax.hist(ref_n, bins=edges, density=True, alpha=0.5, label="ref")
        ax.hist(samp_n, bins=edges, density=True, alpha=0.5, label="sample")
    ax.set_title("Atoms per structure")
    ax.legend()

    fig.suptitle(f"{tag}: sample vs train", y=1.02)
    fig.tight_layout()
    wandb.log({f"{tag}/sample_vs_ref": wandb.Image(fig)}, step=step)
    plt.close(fig)
