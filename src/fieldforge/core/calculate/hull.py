from __future__ import annotations

import ast
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Iterable

import numpy as np
from pathlib import Path

from fieldforge.core.calculate.nequip import (
    make_nequip_batch_relaxer,
    make_nequip_relaxer,
    pmg_to_ase,
)
from fieldforge.core.calculate.relax import (
    load_phase_diagram,
    make_chgnet_and_relaxer,
    make_chgnet_ase_calculator,
)


def gamma_phonon_stability(
    atoms,
    supercell=(2, 2, 2),
    delta=0.02,
    neg_tol=1e-3,
    acoustic_tol=1e-2,
    run_tag="phonon",
):
    import numpy as np
    import tempfile
    from pathlib import Path
    from ase.phonons import Phonons

    out = {
        "ok": False,
        "fail_reason": "",
        "fail_detail": "",
        "min_gamma_freq": float("nan"),
        "min_gamma_freq_all": float("nan"),
        "num_neg_optical": 0,
    }

    try:
        _ = atoms.get_forces()
    except Exception as e:
        out["fail_reason"] = "forces_exception"
        out["fail_detail"] = f"{type(e).__name__}: {str(e)[:120]}"
        return out

    try:
        with tempfile.TemporaryDirectory(prefix=f"{run_tag}_") as d:
            phonon_prefix = str(Path(d) / "ph")
            ph = Phonons(
                atoms, atoms.calc, supercell=supercell, delta=delta, name=phonon_prefix
            )
            try:
                ph.run()
                ph.read(acoustic=True)

                q = np.array([[0.0, 0.0, 0.0]])
                freqs = np.asarray(ph.band_structure(q)[0])
                freqs = np.real_if_close(freqs, tol=1000).astype(float)

                if freqs.size:
                    if not np.all(np.isfinite(freqs)):
                        out["fail_reason"] = "nan_freq"
                        out["fail_detail"] = "non-finite frequencies"
                        return out
                    out["min_gamma_freq_all"] = float(freqs.min())

                    # Drop 3 acoustic modes (near-zero); safer than unconditional drop
                    idx = np.argsort(np.abs(freqs))
                    drop = [k for k in idx if abs(freqs[k]) < acoustic_tol][
                        : min(3, freqs.size)
                    ]
                    if len(drop) < min(3, freqs.size):
                        drop = idx[: min(3, freqs.size)].tolist()

                    keep = np.ones_like(freqs, dtype=bool)
                    keep[drop] = False
                    optical = freqs[keep]
                else:
                    optical = freqs

                if optical.size:
                    out["min_gamma_freq"] = float(optical.min())
                    out["num_neg_optical"] = int((optical < -neg_tol).sum())
                else:
                    out["min_gamma_freq"] = (
                        float(freqs.min()) if freqs.size else float("nan")
                    )
                    out["num_neg_optical"] = (
                        int((freqs < -neg_tol).sum()) if freqs.size else 0
                    )

                if out["num_neg_optical"] > 0:
                    out["fail_reason"] = "imaginary_gamma"
                    return out

                out["ok"] = True
                return out
            finally:
                try:
                    ph.clean()
                except Exception:
                    pass

    except Exception as e:
        out["fail_reason"] = f"phonon_exception:{type(e).__name__}"
        out["fail_detail"] = f"{type(e).__name__}: {str(e)[:120]}"
        return out


def compute_e_above_hull_uncorrected(
    ppd, structure, e_total: float
) -> tuple[float | None, str | None]:
    """Uncorrected parity: e_above_hull = (E_total / num_sites) - e_hull_per_atom."""
    num_sites = structure.num_sites
    if num_sites <= 0:
        return None, "invalid_num_sites"
    try:
        e_hull = ppd.get_hull_energy_per_atom(structure.composition)
    except Exception as exc:
        return None, f"hull_exception:{type(exc).__name__}"
    if not np.isfinite(e_hull) or not np.isfinite(e_total):
        return None, "nan_eabove"
    e_above = (e_total / num_sites) - e_hull
    if not np.isfinite(e_above):
        return None, "nan_eabove"
    return float(e_above), None


def _build_mp2020_parameters(composition: Any, mp2020_compat: Any) -> dict[str, Any]:
    """Build synthetic metadata expected by MP2020 compatibility corrections."""
    sorted_elements = sorted(
        (el for el in composition.elements if composition[el] > 0),
        key=lambda el: el.X,
    )
    most_electroneg = sorted_elements[-1].symbol if sorted_elements else None
    u_settings = mp2020_compat.u_settings.get(most_electroneg, {})
    hubbards = {
        el.symbol: float(u_settings.get(el.symbol, 0.0))
        for el in composition.elements
        if float(u_settings.get(el.symbol, 0.0)) != 0.0
    }
    run_type = "GGA+U" if hubbards else "GGA"
    return {"run_type": run_type, "hubbards": hubbards, "software": "vasp"}


def compute_e_above_hull_mp2020_like(
    ppd,
    structure,
    e_total: float,
    *,
    mp2020_compat: Any | None = None,
    entry_id: str | None = None,
) -> tuple[float | None, str | None]:
    """MP2020-like parity: apply MP2020 correction to an ML entry, then compute hull distance."""
    if not np.isfinite(e_total):
        return None, "nan_eabove"

    try:
        from pymatgen.entries.computed_entries import ComputedStructureEntry
    except Exception as exc:
        return None, f"mp2020_import_exception:{type(exc).__name__}"

    if mp2020_compat is None:
        try:
            from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
        except Exception as exc:
            return None, f"mp2020_import_exception:{type(exc).__name__}"
        mp2020_compat = MaterialsProject2020Compatibility(check_potcar=False)

    try:
        mp2020_params = _build_mp2020_parameters(
            composition=structure.composition,
            mp2020_compat=mp2020_compat,
        )
        raw_entry = ComputedStructureEntry(
            composition=structure.composition,
            energy=float(e_total),
            structure=structure,
            entry_id=entry_id,
            parameters=mp2020_params,
        )
        corrected = mp2020_compat.process_entry(raw_entry.copy(), on_error="raise")
        if corrected is None:
            return None, "mp2020_removed"
        e_above = float(ppd.get_e_above_hull(corrected, allow_negative=True))
    except Exception as exc:
        return None, f"mp2020_exception:{type(exc).__name__}"

    if not np.isfinite(e_above):
        return None, "nan_eabove"
    return float(e_above), None


@dataclass
class _GammaConfig:
    batch_size: int
    relax_steps: int
    supercell: tuple[int, int, int]
    delta: float
    neg_tol: float
    acoustic_tol: float
    device: str | None


@dataclass
class _ThermoConfig:
    batch_size: int
    relax_steps: int
    ppd_path: str
    device: str
    ehull_method: str = "uncorrected"
    mlip: str = "chgnet"
    nequip_compile_path: str | None = None
    nequip_relax_mode: str = "sequential"
    nequip_optimizer: str = "FIRE"
    nequip_cell_filter: str = "none"
    nequip_fmax: float = 0.01
    nequip_max_force_abort: float = 1e6


class ThermoResources:
    """Reuse expensive inputs within one serial evaluation, never per-seed results."""

    def __init__(self) -> None:
        self.load_diagram = lru_cache(maxsize=1)(load_phase_diagram)
        self.make_batch = lru_cache(maxsize=1)(make_nequip_batch_relaxer)


class StabilityLogger:
    def __init__(
        self,
        *,
        gamma_cfg: _GammaConfig | None,
        thermo_cfg: _ThermoConfig | None,
        buffer_mult: int = 5,
        resources: ThermoResources | None = None,
    ) -> None:
        self.gamma_cfg = gamma_cfg
        self.thermo_cfg = thermo_cfg
        self.buffer_mult = max(1, int(buffer_mult))

        self.gamma_buffers: dict[str, list] = defaultdict(list)
        self.thermo_buffers: dict[str, list] = defaultdict(list)

        self._gamma_ready = False
        self._thermo_ready = False

        self._gamma_chgnet = None
        self._gamma_relaxer = None
        self._gamma_calc = None

        self._thermo_relaxer = None
        self._thermo_batch_relaxer = None
        self._thermo_ppd = None
        self._thermo_backend = "chgnet"
        self._thermo_ehull_method = "uncorrected"
        self._thermo_nequip_relax_mode = "sequential"
        self._thermo_mp2020_compat = None
        self._thermo_relaxed_buffer: list | None = None
        # When set to a list, record one dict per relaxed structure
        # (e_above_hull + composition/geometry) for metastable badcase analysis.
        self._thermo_per_struct: list | None = None

        if self.gamma_cfg is not None:
            chgnet, relaxer, dev = make_chgnet_and_relaxer(self.gamma_cfg.device)
            self._gamma_chgnet = chgnet
            self._gamma_relaxer = relaxer
            self._gamma_calc = make_chgnet_ase_calculator(chgnet, dev)
            self._gamma_ready = True

        if self.thermo_cfg is not None:
            backend = str(self.thermo_cfg.mlip).strip().lower()
            if backend == "chgnet":
                if (
                    self.gamma_cfg is not None
                    and self.gamma_cfg.device == self.thermo_cfg.device
                ):
                    self._thermo_relaxer = self._gamma_relaxer
                else:
                    _, relaxer, _ = make_chgnet_and_relaxer(self.thermo_cfg.device)
                    self._thermo_relaxer = relaxer
            elif backend == "nequip":
                if not self.thermo_cfg.nequip_compile_path:
                    raise ValueError(
                        "NequIP thermo backend requires --nequip_compile_path."
                    )
                relax_mode = str(
                    getattr(self.thermo_cfg, "nequip_relax_mode", "sequential")
                ).strip().lower()
                if relax_mode not in {"sequential", "batch"}:
                    raise ValueError(
                        "Unsupported NequIP relax mode. "
                        "Choose from: sequential, batch."
                    )
                self._thermo_nequip_relax_mode = relax_mode
                if relax_mode == "batch":
                    make_batch = resources.make_batch if resources else make_nequip_batch_relaxer
                    _, batch_relaxer, _, _ = make_batch(
                        compile_path=self.thermo_cfg.nequip_compile_path,
                        stability_device=self.thermo_cfg.device,
                        optimizer_name=self.thermo_cfg.nequip_optimizer,
                        cell_filter=self.thermo_cfg.nequip_cell_filter,
                        max_force_abort=self.thermo_cfg.nequip_max_force_abort,
                    )
                    self._thermo_relaxer = batch_relaxer
                    self._thermo_batch_relaxer = batch_relaxer
                else:
                    _, relaxer, _, _ = make_nequip_relaxer(
                        compile_path=self.thermo_cfg.nequip_compile_path,
                        stability_device=self.thermo_cfg.device,
                        optimizer_name=self.thermo_cfg.nequip_optimizer,
                        cell_filter=self.thermo_cfg.nequip_cell_filter,
                        fmax=self.thermo_cfg.nequip_fmax,
                        max_force_abort=self.thermo_cfg.nequip_max_force_abort,
                    )
                    self._thermo_relaxer = relaxer
            else:
                raise ValueError(f"Unsupported thermo MLIP backend: {backend!r}")

            self._thermo_backend = backend
            ehull_method = str(self.thermo_cfg.ehull_method).strip().lower()
            if ehull_method not in {"uncorrected", "mp2020_like"}:
                raise ValueError(
                    f"Unsupported thermo e_hull method: {ehull_method!r}. "
                    "Choose from: uncorrected, mp2020_like."
                )
            self._thermo_ehull_method = ehull_method
            if ehull_method == "mp2020_like":
                from pymatgen.entries.compatibility import (
                    MaterialsProject2020Compatibility,
                )

                self._thermo_mp2020_compat = MaterialsProject2020Compatibility(
                    check_potcar=False
                )
            load_diagram = resources.load_diagram if resources else load_phase_diagram
            self._thermo_ppd = load_diagram(self.thermo_cfg.ppd_path)
            self._thermo_ready = True

    @classmethod
    def from_args(cls, args) -> "StabilityLogger | None":
        gamma_cfg = None
        thermo_cfg = None

        if getattr(args, "gamma_phonon_check", False):
            gamma_device = args.gamma_stability_device or "cpu"
            gamma_cfg = _GammaConfig(
                batch_size=max(1, int(args.gamma_phonon_batch)),
                relax_steps=int(args.gamma_relax_steps),
                supercell=tuple(args.gamma_phonon_supercell),
                delta=float(args.gamma_phonon_delta),
                neg_tol=float(args.gamma_phonon_neg_tol),
                acoustic_tol=float(args.gamma_phonon_acoustic_tol),
                device=gamma_device,
            )

        if getattr(args, "thermo_stability_check", False):
            if args.thermo_ppd_mp is None or not Path(args.thermo_ppd_mp).exists():
                raise FileNotFoundError(
                    "Thermo stability requires --thermo_ppd_mp pointing to a valid PPD pickle."
                )
            thermo_device = args.thermo_stability_device or "cpu"
            thermo_mlip = str(getattr(args, "thermo_mlip", "chgnet")).strip().lower()
            nequip_compile_path = getattr(args, "nequip_compile_path", None)
            thermo_cfg = _ThermoConfig(
                batch_size=max(1, int(args.thermo_stability_batch)),
                relax_steps=int(args.thermo_relax_steps),
                ppd_path=str(args.thermo_ppd_mp),
                device=thermo_device,
                ehull_method=str(getattr(args, "thermo_ehull_method", "uncorrected")),
                mlip=thermo_mlip,
                nequip_compile_path=(
                    str(nequip_compile_path) if nequip_compile_path else None
                ),
                nequip_relax_mode=str(
                    getattr(args, "nequip_relax_mode", "sequential")
                ),
                nequip_optimizer=str(getattr(args, "nequip_optimizer", "FIRE")),
                nequip_cell_filter=str(getattr(args, "nequip_cell_filter", "none")),
                nequip_fmax=float(getattr(args, "nequip_fmax", 0.01)),
                nequip_max_force_abort=float(
                    getattr(args, "nequip_max_force_abort", 1e6)
                ),
            )

        if gamma_cfg is None and thermo_cfg is None:
            return None

        return cls(gamma_cfg=gamma_cfg, thermo_cfg=thermo_cfg)

    def update(
        self,
        structures: Iterable,
        *,
        tag: str,
        step: int,
        log_fn: Callable[..., None],
        enabled: bool,
    ) -> None:
        if not enabled:
            return
        structs = list(structures)
        if not structs:
            return
        if self._gamma_ready:
            self._update_gamma(structs, tag=tag, step=step, log_fn=log_fn, enabled=enabled)
        if self._thermo_ready:
            self._update_thermo(structs, tag=tag, step=step, log_fn=log_fn, enabled=enabled)

    @property
    def thermo_backend(self) -> str:
        return str(self._thermo_backend)

    def _trim_buffer(self, buf: list, batch_size: int) -> list:
        buffer_max = batch_size * self.buffer_mult
        if len(buf) > buffer_max:
            return buf[-buffer_max:]
        return buf

    @staticmethod
    def _thermo_exception_reason(exc: Exception) -> tuple[str, bool]:
        message = str(exc).strip().lower()
        if "force divergence" in message:
            return "relax_divergence", True
        if "non-finite" in message:
            return "relax_non_finite", True
        return f"exception:{type(exc).__name__}", False

    @staticmethod
    def _is_structure_level_batch_exception(exc: Exception) -> bool:
        message = str(exc).strip().lower()
        return ("force divergence" in message) or ("non-finite" in message)

    @staticmethod
    def _extract_batched_failure_indices(exc: Exception, batch_size: int) -> list[int]:
        message = str(exc)
        match = re.search(r"systems\s+(\[[^\]]*\])", message)
        if match is None:
            return []
        try:
            parsed = ast.literal_eval(match.group(1))
        except (SyntaxError, ValueError):
            return []
        if not isinstance(parsed, list):
            return []
        seen: set[int] = set()
        indices: list[int] = []
        for item in parsed:
            try:
                idx = int(item)
            except (TypeError, ValueError):
                continue
            if idx < 0 or idx >= batch_size or idx in seen:
                continue
            seen.add(idx)
            indices.append(idx)
        return indices

    def _update_gamma(
        self,
        structures: list,
        *,
        tag: str,
        step: int,
        log_fn: Callable[..., None],
        enabled: bool,
    ) -> None:
        cfg = self.gamma_cfg
        if cfg is None or not self._gamma_ready:
            return
        buf = self.gamma_buffers[tag]
        buf.extend(structures)
        self.gamma_buffers[tag] = self._trim_buffer(buf, cfg.batch_size)
        if len(self.gamma_buffers[tag]) < cfg.batch_size:
            return
        batch = self.gamma_buffers[tag][: cfg.batch_size]
        self.gamma_buffers[tag] = self.gamma_buffers[tag][cfg.batch_size :]

        checked = 0
        ok = 0
        minfreqs = []
        fail_reasons: dict[str, int] = {}

        for struct in batch:
            try:
                relaxation = self._gamma_relaxer.relax(
                    struct,
                    steps=cfg.relax_steps,
                    verbose=False,
                )
                struct_relaxed = relaxation["final_structure"]
            except Exception:
                fail_reasons["relax_exception"] = fail_reasons.get("relax_exception", 0) + 1
                continue

            try:
                atoms = pmg_to_ase(struct_relaxed)
                atoms.pbc = True
                atoms.calc = self._gamma_calc
            except Exception:
                fail_reasons["ase_convert_exception"] = (
                    fail_reasons.get("ase_convert_exception", 0) + 1
                )
                continue

            checked += 1
            res = gamma_phonon_stability(
                atoms,
                supercell=cfg.supercell,
                delta=cfg.delta,
                neg_tol=cfg.neg_tol,
                acoustic_tol=cfg.acoustic_tol,
            )
            if res["ok"]:
                ok += 1
                minfreqs.append(res["min_gamma_freq"])
            else:
                fail_reasons[res["fail_reason"]] = fail_reasons.get(res["fail_reason"], 0) + 1

        payload = {
            f"{tag}/gamma_phonon_checked": float(checked),
            f"{tag}/gamma_phonon_ok_rate": float(ok) / float(max(1, checked)),
        }
        if minfreqs:
            payload[f"{tag}/gamma_phonon_min_freq_mean"] = float(sum(minfreqs) / len(minfreqs))
        for reason, cnt in fail_reasons.items():
            payload[f"{tag}/gamma_phonon_fail/{reason}"] = float(cnt)

        log_fn(payload, step=step, enabled=enabled)

    def _update_thermo(
        self,
        structures: list,
        *,
        tag: str,
        step: int,
        log_fn: Callable[..., None],
        enabled: bool,
    ) -> None:
        cfg = self.thermo_cfg
        if cfg is None or not self._thermo_ready:
            return
        buf = self.thermo_buffers[tag]
        buf.extend(structures)
        self.thermo_buffers[tag] = self._trim_buffer(buf, cfg.batch_size)
        if len(self.thermo_buffers[tag]) < cfg.batch_size:
            return
        batch = self.thermo_buffers[tag][: cfg.batch_size]
        self.thermo_buffers[tag] = self.thermo_buffers[tag][cfg.batch_size :]

        e_above = []
        stable_count = 0
        metastable_count = 0
        success_count = 0
        failed_count = 0
        divergence_count = 0
        fail_reasons: dict[str, int] = {}
        ehull_method = str(self._thermo_ehull_method).strip().lower()

        def record_failure(
            reason: str,
            *,
            count: int = 1,
            is_divergence: bool = False,
        ) -> None:
            nonlocal failed_count, divergence_count
            if count <= 0:
                return
            failed_count += int(count)
            fail_reasons[reason] = fail_reasons.get(reason, 0) + int(count)
            if is_divergence:
                divergence_count += int(count)

        def record_relaxation(relaxation) -> None:
            nonlocal success_count, stable_count, metastable_count
            e_relax_total = relaxation["trajectory"].energies[-1]
            hull_struct = relaxation["final_structure"]
            if self._thermo_relaxed_buffer is not None:
                self._thermo_relaxed_buffer.append(hull_struct)
            if ehull_method == "mp2020_like":
                e_above_val, fail_reason = compute_e_above_hull_mp2020_like(
                    self._thermo_ppd,
                    hull_struct,
                    e_relax_total,
                    mp2020_compat=self._thermo_mp2020_compat,
                )
            else:
                e_above_val, fail_reason = compute_e_above_hull_uncorrected(
                    self._thermo_ppd,
                    hull_struct,
                    e_relax_total,
                )
            def _struct_meta(hs) -> dict:
                comp = hs.composition.element_composition
                return {
                    "reduced_formula": hs.composition.reduced_formula,
                    "formula": hs.composition.formula,
                    "nsites": int(len(hs)),
                    "n_elements": int(len(comp)),
                    "elements": [e.symbol for e in comp],
                    "volume": float(hs.volume),
                }

            if fail_reason is not None:
                record_failure(fail_reason)
                if self._thermo_per_struct is not None:
                    self._thermo_per_struct.append(
                        {"status": "hull_fail", "fail_reason": fail_reason, **_struct_meta(hull_struct)}
                    )
                return
            if e_above_val is not None:
                e_above_val = float(e_above_val)
                e_above.append(e_above_val)
                success_count += 1
                stable_count += int(e_above_val <= 0.0)
                metastable_count += int(e_above_val <= 0.1)
                if self._thermo_per_struct is not None:
                    self._thermo_per_struct.append(
                        {
                            "status": "ok",
                            "e_above_hull": e_above_val,
                            "metastable": bool(e_above_val <= 0.1),
                            "stable": bool(e_above_val <= 0.0),
                            **_struct_meta(hull_struct),
                        }
                    )

        def relax_sequential(structures: list) -> None:
            for struct in structures:
                try:
                    relaxation = self._thermo_relaxer.relax(
                        struct,
                        steps=cfg.relax_steps,
                        verbose=False,
                    )
                    record_relaxation(relaxation)
                except Exception as exc:
                    reason, is_divergence = self._thermo_exception_reason(exc)
                    record_failure(reason, is_divergence=is_divergence)

        def relax_batched(structures: list) -> None:
            if not structures:
                return
            try:
                relaxations = self._thermo_batch_relaxer.relax_many(
                    structures,
                    steps=cfg.relax_steps,
                    verbose=False,
                )
                if len(relaxations) != len(structures):
                    raise RuntimeError(
                        "Batched NequIP returned a mismatched number of relaxations: "
                        f"{len(relaxations)} for batch of {len(structures)}"
                    )
                for relaxation in relaxations:
                    record_relaxation(relaxation)
            except Exception as exc:
                if not self._is_structure_level_batch_exception(exc):
                    raise
                reason, is_divergence = self._thermo_exception_reason(exc)
                offender_indices = self._extract_batched_failure_indices(
                    exc,
                    len(structures),
                )
                if offender_indices:
                    offender_set = set(offender_indices)
                    record_failure(
                        reason,
                        count=len(offender_set),
                        is_divergence=is_divergence,
                    )
                    survivors = [
                        struct
                        for idx, struct in enumerate(structures)
                        if idx not in offender_set
                    ]
                    if survivors:
                        relax_batched(survivors)
                    return
                if len(structures) <= 1:
                    record_failure(reason, is_divergence=is_divergence)
                    return
                midpoint = len(structures) // 2
                relax_batched(structures[:midpoint])
                relax_batched(structures[midpoint:])

        if (
            self._thermo_backend == "nequip"
            and self._thermo_nequip_relax_mode == "batch"
            and self._thermo_batch_relaxer is not None
        ):
            relax_batched(batch)
        else:
            relax_sequential(batch)

        payload: dict[str, float] = {
            f"{tag}/thermo_checked": float(len(batch)),
            f"{tag}/thermo_success": float(success_count),
            f"{tag}/thermo_failed": float(failed_count),
            f"{tag}/thermo_divergence": float(divergence_count),
            f"{tag}/thermo_stable_count": float(stable_count),
            f"{tag}/thermo_metastable_count": float(metastable_count),
        }
        payload[f"{tag}/thermo_ehull_is_mp2020_like"] = (
            1.0 if ehull_method == "mp2020_like" else 0.0
        )
        payload[f"{tag}/thermo_ehull_is_uncorrected"] = (
            1.0 if ehull_method == "uncorrected" else 0.0
        )
        if batch:
            payload[f"{tag}/thermo_stable_rate"] = float(stable_count) / float(len(batch))
            payload[f"{tag}/thermo_metastable_rate"] = float(metastable_count) / float(
                len(batch)
            )
        if e_above:
            payload[f"{tag}/thermo_e_above_hull_mean"] = float(np.mean(e_above))
        for reason, cnt in fail_reasons.items():
            payload[f"{tag}/thermo_fail/{reason}"] = float(cnt)
        log_fn(payload, step=step, enabled=enabled)
