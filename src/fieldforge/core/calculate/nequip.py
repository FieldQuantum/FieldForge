"""NequIP MLIP backend: compiled-artifact path resolution, calculator construction, relaxers.

Split out of sample_stats.py (later structure_stats.py) -- it has nothing to do with
"structure statistics" and only historically shared the same file. All three parts are
NequIP-specific and tightly coupled to each other:

1) Compiled-artifact (.nequip.pt2) path resolution -- resolve_nequip_compiled_model and its
   private helpers, picking the right artifact for the three input forms glob / directory /
   single file; --nequip_relax_mode {sequential, batch} maps to the two AOT targets
   (ase / batch).
2) ASE / batch calculator construction -- make_nequip_ase_calculator (NequIPCalculator
   + float64 input patch), make_nequip_batch_calculator (NequIPTorchSimCalc +
   contiguous row-vector cell patch).
3) Relaxers -- NequIPRelaxer (sequential, ASE optimizer) / NequIPBatchRelaxer (batched,
   torch_sim FIRE) and their factory functions make_nequip_relaxer /
   make_nequip_batch_relaxer; pmg_to_ase / ase_to_pmg are the pymatgen<->ASE structure
   conversions they use internally (ase_to_pmg is only used here; pmg_to_ase is also
   borrowed by calculate/hull.py and components/sample.py, and both live together in this
   more cohesive home to avoid a mutual import with hull.py).
"""

from __future__ import annotations

import os
import warnings
from glob import glob
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch


def _relax_progress_every() -> int:
    """Progress print interval (in steps) for batched relaxation; 0 = no printing (default).

    Watchdogs of outer long-running jobs (such as run_with_progress_watchdog.py in
    scripts/rl) judge whether a process is stuck by its output; a batched relaxation of
    several hundred structures over a hundred-plus steps that prints nothing in between
    would be misjudged as stuck and killed. Set FIELDFORGE_RELAX_PROGRESS_EVERY=N to print
    one line every N steps.
    """
    raw = os.environ.get("FIELDFORGE_RELAX_PROGRESS_EVERY", "0")
    try:
        every = int(raw)
    except ValueError as exc:
        raise ValueError(
            "FIELDFORGE_RELAX_PROGRESS_EVERY must be a non-negative integer"
        ) from exc
    if every < 0:
        raise ValueError("FIELDFORGE_RELAX_PROGRESS_EVERY must be a non-negative integer")
    return every


def _iter_nequip_search_paths(path: Path) -> list[Path]:
    """Candidate roots to search for a NequIP compiled artifact.

    Resolved purely relative to CWD (or as-is if `path` is already absolute).
    There used to be a second candidate rooted at a `__file__`-derived "repo
    root", but this package is pip-installable — once installed, `__file__`
    lives under site-packages and no `parents[N]` walk can land back on the
    user's repo/data checkout, so that notion doesn't exist here. The normal
    invocation (run from the repo root, pass a repo-relative glob such as
    `data/mlip/nequip/*.nequip.pt2` — see README section 3, "Thermo stability backends" /
    configs/eval/dng.yaml's `nequip_compile_path`) already resolves correctly through
    plain CWD resolution.
    """
    return [path]


def _is_glob_pattern(path: Path) -> bool:
    return any(ch in str(path) for ch in "*?[]")


def _resolve_explicit_nequip_file(compile_path: str | Path) -> Path | None:
    path = Path(compile_path)
    for candidate in _iter_nequip_search_paths(path):
        if candidate.is_file():
            if not str(candidate).endswith(".nequip.pt2"):
                raise ValueError(
                    "NequIP thermo/runtime expects AOTInductor `.nequip.pt2` artifacts. "
                    f"Got direct file path: {candidate!s}"
                )
            return candidate.resolve()
    return None


def _collect_nequip_compiled_model_candidates(compile_path: str | Path) -> list[Path]:
    path = Path(compile_path)
    candidates: set[Path] = set()

    for root in _iter_nequip_search_paths(path):
        if root.is_dir():
            candidates.update(p.resolve() for p in root.rglob("*.nequip.pt2"))
            continue
        if _is_glob_pattern(root):
            candidates.update(
                Path(p).resolve()
                for p in glob(str(root), recursive=True)
                if Path(p).is_file() and str(p).endswith(".nequip.pt2")
            )

    return sorted(candidates)


def _nequip_target_input_keys() -> dict[str, tuple[str, ...]]:
    from nequip.scripts._compile_utils import (
        AOTI_ASE_TARGET,
        AOTI_BATCH_TARGET,
        COMPILE_TARGET_DICT,
    )

    return {
        "ase": tuple(COMPILE_TARGET_DICT[AOTI_ASE_TARGET]["input"]),
        "batch": tuple(COMPILE_TARGET_DICT[AOTI_BATCH_TARGET]["input"]),
    }


def _inspect_nequip_compiled_model(path: str | Path) -> dict[str, Any]:
    from nequip.utils.aoti_metadata import NEQUIP_AOTI_INPUTS_KEY, parse_aoti_keys

    model_path = Path(path).resolve()
    compiled_model = torch._inductor.aoti_load_package(
        str(model_path),
        run_single_threaded=True,
    )
    metadata = dict(compiled_model.get_metadata())
    del compiled_model

    serialized_inputs = metadata.get(NEQUIP_AOTI_INPUTS_KEY)
    if not serialized_inputs:
        raise ValueError(
            "Compiled model is missing `nequip_aoti_inputs` metadata. "
            "Recompile with a newer `nequip-compile`."
        )

    input_keys = tuple(parse_aoti_keys(serialized_inputs))
    for target, expected_inputs in _nequip_target_input_keys().items():
        if input_keys == expected_inputs:
            return {
                "path": str(model_path),
                "target": target,
                "input_keys": input_keys,
            }

    raise ValueError(
        "Compiled model inputs do not match NequIP ASE or batch targets. "
        f"Found inputs: {list(input_keys)!r}"
    )


def _format_nequip_candidate_detail(path: str, *, target: str | None, error: str | None) -> str:
    if target is not None:
        return f"{path} [target={target}]"
    if error:
        return f"{path} [uninspectable: {error}]"
    return f"{path} [target=unknown]"


def resolve_nequip_compiled_model(
    compile_path: str | Path,
    *,
    expected_target: str | None = None,
) -> str:
    if expected_target is not None and expected_target not in {"ase", "batch"}:
        raise ValueError(
            f"Unsupported expected NequIP target {expected_target!r}. "
            "Choose from: ase, batch."
        )

    explicit_file = _resolve_explicit_nequip_file(compile_path)
    if explicit_file is not None:
        if expected_target is None:
            return str(explicit_file)
        info = _inspect_nequip_compiled_model(explicit_file)
        if info["target"] != expected_target:
            raise ValueError(
                "NequIP compiled model target mismatch: "
                f"requested {expected_target!r}, but `{explicit_file}` is "
                f"target={info['target']!r}."
            )
        return str(explicit_file)

    candidates = _collect_nequip_compiled_model_candidates(compile_path)
    if not candidates:
        target_msg = f" for target={expected_target}" if expected_target else ""
        raise FileNotFoundError(
            "Could not resolve any NequIP `.nequip.pt2` artifacts "
            f"from {compile_path!r}{target_msg}."
        )

    if expected_target is None:
        if len(candidates) == 1:
            return str(candidates[0])
        msg = ", ".join(str(path) for path in candidates[:5])
        raise FileNotFoundError(
            f"Matched {len(candidates)} NequIP models for {compile_path!r} "
            f"(first 5: {msg}). Please provide a specific path."
        )

    inspected: list[dict[str, Any]] = []
    matched: list[str] = []
    for candidate in candidates:
        try:
            info = _inspect_nequip_compiled_model(candidate)
            inspected.append(
                {
                    "path": info["path"],
                    "target": info["target"],
                    "error": None,
                }
            )
            if info["target"] == expected_target:
                matched.append(info["path"])
        except Exception as exc:
            inspected.append(
                {
                    "path": str(candidate),
                    "target": None,
                    "error": f"{exc.__class__.__name__}: {exc}",
                }
            )

    if len(matched) == 1:
        return matched[0]

    details = "; ".join(
        _format_nequip_candidate_detail(
            item["path"],
            target=item["target"],
            error=item["error"],
        )
        for item in inspected[:10]
    )

    if not matched:
        raise FileNotFoundError(
            "Could not find a NequIP compiled model matching "
            f"target={expected_target!r} from {compile_path!r}. "
            f"Candidates: {details}"
        )

    raise ValueError(
        "Matched multiple NequIP compiled models for "
        f"target={expected_target!r} from {compile_path!r}. "
        f"Candidates: {details}"
    )


def _resolve_nequip_device(stability_device: str) -> str:
    if stability_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if stability_device != "cpu" and not torch.cuda.is_available():
        return "cpu"
    return stability_device


def _cast_atomic_data_floating_tensors(
    data: dict[str, torch.Tensor],
    *,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    out = dict(data)
    for key, value in out.items():
        if torch.is_tensor(value) and value.is_floating_point() and value.dtype != dtype:
            out[key] = value.to(dtype=dtype)
    return out


def patch_nequip_ase_calc_float64_inputs(calculator):
    """Force float64 graph inputs for NequIP ASE calculator calls.

    NequIP's ASE integration builds tensors through ``from_ase()``, which follows
    ``torch.get_default_dtype()``. We restore the caller's default dtype after
    loading compiled models, so without an explicit cast the sequential ASE path
    can end up feeding float32 positions/cells into a float64-oriented model.
    """

    if getattr(calculator, "_atomreps_float64_ase_inputs_patch", False):
        return calculator

    original_atoms_to_data = calculator.atoms_to_data

    def _patched_atoms_to_data(self, atoms):
        data = original_atoms_to_data(atoms)
        return _cast_atomic_data_floating_tensors(data, dtype=torch.float64)

    calculator.atoms_to_data = MethodType(_patched_atoms_to_data, calculator)
    calculator._atomreps_float64_ase_inputs_patch = True
    return calculator


def make_nequip_ase_calculator(compiled_model: str, stability_device: str):
    try:  # required only for some compiled model backends
        import cuequivariance_torch  # noqa: F401
        import openequivariance  # noqa: F401
    except ImportError:
        pass

    from nequip.integrations.ase import NequIPCalculator

    stability_device = _resolve_nequip_device(stability_device)

    prev_default_dtype = torch.get_default_dtype()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Trying to use model type names")
            calc = NequIPCalculator.from_compiled_model(
                compile_path=compiled_model,
                device=stability_device,
            )
            calc = patch_nequip_ase_calc_float64_inputs(calc)
    finally:
        # NequIP compiled model loading mutates torch global default dtype.
        torch.set_default_dtype(prev_default_dtype)
    return calc, stability_device


class _ContiguousRowVectorCellStateProxy:
    """Proxy a torch-sim state while materializing row-vector cells contiguously."""

    def __init__(self, state) -> None:
        object.__setattr__(self, "_state", state)

    def __getattr__(self, name: str):
        if name == "row_vector_cell":
            return self._state.row_vector_cell.contiguous()
        return getattr(self._state, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._state, name, value)


def patch_nequip_torchsim_calc_contiguous_row_vector_cell(calculator):
    """Wrap NequIP TorchSim forward so model cell input is contiguous.

    TorchSim exposes ``row_vector_cell`` as a transpose view of ``state.cell``.
    Some downstream Warp-backed paths reject the resulting non-contiguous
    ``(batch, 3, 3)`` tensor when stress/cell-filter code is active.
    """

    if getattr(calculator, "_atomreps_contiguous_row_vector_cell_patch", False):
        return calculator

    original_forward = calculator.forward

    def _patched_forward(self, state):
        proxy_state = _ContiguousRowVectorCellStateProxy(state)
        return original_forward(proxy_state)

    calculator.forward = MethodType(_patched_forward, calculator)
    calculator._atomreps_contiguous_row_vector_cell_patch = True
    return calculator


def make_nequip_batch_calculator(compiled_model: str, stability_device: str):
    try:  # required only for some compiled model backends
        import cuequivariance_torch  # noqa: F401
        import openequivariance  # noqa: F401
    except ImportError:
        pass

    try:
        from nequip.integrations.torchsim import NequIPTorchSimCalc
    except Exception as exc:
        raise RuntimeError(
            "Could not import NequIP TorchSim integration. Install a NequIP build "
            "that includes `nequip.integrations.torchsim` and install `torch_sim`."
        ) from exc

    stability_device = _resolve_nequip_device(stability_device)

    prev_default_dtype = torch.get_default_dtype()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Trying to use model type names")
            calc = NequIPTorchSimCalc.from_compiled_model(
                compile_path=compiled_model,
                device=stability_device,
            )
            calc = patch_nequip_torchsim_calc_contiguous_row_vector_cell(calc)
    finally:
        # NequIP compiled model loading mutates torch global default dtype.
        torch.set_default_dtype(prev_default_dtype)
    return calc, stability_device


def torch_system_max_forces(forces: torch.Tensor, system_idx: torch.Tensor) -> list[float]:
    """Return per-system maxima in index order, including NaN for missing IDs."""
    norms = torch.linalg.vector_norm(forces.detach(), dim=1)
    if not norms.numel():
        return []
    maxima = norms.new_full((int(system_idx.max().item()) + 1,), -torch.inf)
    maxima.scatter_reduce_(0, system_idx.long(), norms, reduce="amax")
    return [float("nan") if x == -torch.inf else x for x in maxima.tolist()]


def _check_batch_step(state, max_force_abort: float) -> None:
    """Check every FIRE step with one host synchronization on the common path."""
    energy_ok = torch.isfinite(state.energy).all()
    forces_ok = torch.isfinite(state.forces).all()
    valid = energy_ok & forces_ok
    if np.isfinite(max_force_abort) and state.forces.numel():
        # Compare in double precision, as in the original Python float comparison.
        # Only a failing batch needs individual IDs for the retry logic.
        peak = torch.linalg.vector_norm(state.forces.detach(), dim=1).amax()
        valid = valid & (peak.double() <= max_force_abort)
    if valid.item():
        return
    if not energy_ok.item():
        raise RuntimeError("Non-finite batch energy detected during relaxation")
    if not forces_ok.item():
        raise RuntimeError("Non-finite batch forces detected during relaxation")
    maxima = torch_system_max_forces(state.forces, state.system_idx)
    offenders = [idx for idx, force in enumerate(maxima) if force > max_force_abort]
    raise RuntimeError(
        "Force divergence detected in batched relaxation for "
        f"systems {offenders}; max force threshold={max_force_abort:.3e}"
    )


class _EnergyTrajectory:
    def __init__(self, energies: list[float]) -> None:
        self.energies = energies


class NequIPRelaxer:
    def __init__(
        self,
        *,
        calculator,
        optimizer_cls,
        filter_cls,
        fmax: float,
        max_force_abort: float,
    ) -> None:
        self.calculator = calculator
        self.optimizer_cls = optimizer_cls
        self.filter_cls = filter_cls
        self.fmax = float(fmax)
        self.max_force_abort = float(max_force_abort)

    def relax(self, struct, steps: int = 200, verbose: bool = False) -> dict[str, Any]:
        del verbose
        atoms = pmg_to_ase(struct)
        atoms.pbc = True
        atoms.calc = self.calculator
        target = atoms if self.filter_cls is None else self.filter_cls(atoms)

        nsteps = 0
        if steps > 0:
            with self.optimizer_cls(target, logfile=None) as optimizer:
                for _ in range(steps):
                    optimizer.step()
                    forces = target.get_forces()
                    if forces.size:
                        max_force = float(np.linalg.norm(forces, axis=1).max())
                        if not np.isfinite(max_force):
                            raise RuntimeError("Non-finite force detected during relaxation")
                        if np.isfinite(self.max_force_abort) and max_force > self.max_force_abort:
                            raise RuntimeError(
                                "Force divergence detected: "
                                f"max force {max_force:.3e} > {self.max_force_abort:.3e}"
                            )
                nsteps = int(getattr(optimizer, "nsteps", steps))

        final_atoms = target.atoms if hasattr(target, "atoms") else target
        final_structure = ase_to_pmg(final_atoms)
        total_energy = float(final_atoms.get_potential_energy())
        if not np.isfinite(total_energy):
            raise RuntimeError("Non-finite final energy detected during relaxation")
        return {
            "final_structure": final_structure,
            "trajectory": _EnergyTrajectory([total_energy]),
            "nsteps": nsteps,
        }


class NequIPBatchRelaxer:
    def __init__(
        self,
        *,
        calculator,
        cell_filter: str,
        max_force_abort: float,
    ) -> None:
        self.calculator = calculator
        self.cell_filter = str(cell_filter).lower()
        self.max_force_abort = float(max_force_abort)

    def _resolve_cell_filter(self, ts):
        if self.cell_filter == "none":
            return None
        if self.cell_filter == "frechet":
            return ts.CellFilter.frechet
        raise ValueError(
            "Batched NequIP only supports cell_filter='none' or 'frechet'. "
            f"Got: {self.cell_filter!r}"
        )

    def relax_many(
        self,
        structs,
        steps: int = 200,
        verbose: bool = False,
    ) -> list[dict[str, Any]]:
        del verbose
        structures = list(structs)
        if not structures:
            return []

        try:
            import torch_sim as ts
        except Exception as exc:
            raise RuntimeError(
                "Could not import `torch_sim`. Install `torch-sim-atomistic`."
            ) from exc

        state = ts.io.structures_to_state(
            structures,
            device=self.calculator.device,
            dtype=self.calculator.dtype,
        )
        cell_filter_arg = self._resolve_cell_filter(ts)

        if steps > 0:
            optim_state = ts.fire_init(
                state=state,
                model=self.calculator,
                cell_filter=cell_filter_arg,
                fire_flavor="ase_fire",
            )
            progress_every = _relax_progress_every()
            for step_index in range(int(steps)):
                optim_state = ts.fire_step(
                    state=optim_state,
                    model=self.calculator,
                    fire_flavor="ase_fire",
                )
                _check_batch_step(optim_state, self.max_force_abort)
                completed_steps = step_index + 1
                if progress_every and (
                    completed_steps % progress_every == 0 or completed_steps == int(steps)
                ):
                    print(
                        "[nequip-relax-progress] "
                        f"systems={len(structures)} steps={completed_steps}/{int(steps)}",
                        flush=True,
                    )
            final_structures = ts.io.state_to_structures(optim_state)
            energies = optim_state.energy.detach().cpu().numpy()
            nsteps = int(steps)
        else:
            model_output = self.calculator(state)
            if not torch.isfinite(model_output["energy"]).all():
                raise RuntimeError("Non-finite batch energy detected in single-point mode")
            if not torch.isfinite(model_output["forces"]).all():
                raise RuntimeError("Non-finite batch forces detected in single-point mode")
            final_structures = list(structures)
            energies = model_output["energy"].detach().cpu().numpy()
            nsteps = 0

        return [
            {
                "final_structure": final_structure,
                "trajectory": _EnergyTrajectory([float(total_energy)]),
                "nsteps": nsteps,
            }
            for final_structure, total_energy in zip(final_structures, energies, strict=True)
        ]

    def relax(self, struct, steps: int = 200, verbose: bool = False) -> dict[str, Any]:
        return self.relax_many([struct], steps=steps, verbose=verbose)[0]


def make_nequip_relaxer(
    *,
    compile_path: str | Path,
    stability_device: str,
    optimizer_name: str = "FIRE",
    cell_filter: str = "none",
    fmax: float = 0.01,
    max_force_abort: float = 1e6,
):
    import ase.optimize
    from ase.filters import ExpCellFilter, FrechetCellFilter

    optimizer_map = {
        "FIRE": ase.optimize.FIRE,
        "LBFGS": ase.optimize.LBFGS,
        "BFGS": ase.optimize.BFGS,
        "BFGSLineSearch": ase.optimize.BFGSLineSearch,
        "LBFGSLineSearch": ase.optimize.LBFGSLineSearch,
    }
    if optimizer_name not in optimizer_map:
        allowed = ", ".join(sorted(optimizer_map))
        raise ValueError(f"Unsupported NequIP optimizer {optimizer_name!r}. Choose from: {allowed}")

    filter_map = {
        "none": None,
        "frechet": FrechetCellFilter,
        "exp": ExpCellFilter,
    }
    filter_key = str(cell_filter).lower()
    if filter_key not in filter_map:
        allowed = ", ".join(sorted(filter_map))
        raise ValueError(f"Unsupported NequIP cell filter {cell_filter!r}. Choose from: {allowed}")

    model_path = resolve_nequip_compiled_model(compile_path, expected_target="ase")
    calc, resolved_device = make_nequip_ase_calculator(
        compiled_model=model_path,
        stability_device=stability_device,
    )
    relaxer = NequIPRelaxer(
        calculator=calc,
        optimizer_cls=optimizer_map[optimizer_name],
        filter_cls=filter_map[filter_key],
        fmax=fmax,
        max_force_abort=max_force_abort,
    )
    return calc, relaxer, resolved_device, model_path


def make_nequip_batch_relaxer(
    *,
    compile_path: str | Path,
    stability_device: str,
    optimizer_name: str = "FIRE",
    cell_filter: str = "none",
    max_force_abort: float = 1e6,
):
    if str(optimizer_name) != "FIRE":
        raise ValueError(
            "Batched NequIP currently supports only optimizer_name='FIRE'. "
            f"Got: {optimizer_name!r}"
        )

    filter_key = str(cell_filter).lower()
    if filter_key not in {"none", "frechet"}:
        raise ValueError(
            "Batched NequIP currently supports only cell_filter='none' or 'frechet'. "
            f"Got: {cell_filter!r}"
        )

    model_path = resolve_nequip_compiled_model(compile_path, expected_target="batch")
    calc, resolved_device = make_nequip_batch_calculator(
        compiled_model=model_path,
        stability_device=stability_device,
    )
    relaxer = NequIPBatchRelaxer(
        calculator=calc,
        cell_filter=filter_key,
        max_force_abort=max_force_abort,
    )
    return calc, relaxer, resolved_device, model_path


def pmg_to_ase(struct):
    from pymatgen.io.ase import AseAtomsAdaptor

    return AseAtomsAdaptor.get_atoms(struct)


def ase_to_pmg(atoms):
    from pymatgen.io.ase import AseAtomsAdaptor

    return AseAtomsAdaptor.get_structure(atoms)
