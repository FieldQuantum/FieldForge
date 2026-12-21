"""Regression tests for batched force checks and multi-seed evaluation."""

from types import SimpleNamespace

import pytest
import torch

from fieldforge.core.calculate import hull, nequip


def test_force_maxima_preserve_missing_systems_and_order():
    forces = torch.tensor([[0., 3., 4.], [0., 0., 1.], [6., 8., 0.]])
    ids = torch.tensor([2, 0, 2], dtype=torch.int32)
    values = nequip.torch_system_max_forces(forces, ids)
    assert values == pytest.approx([1., float("nan"), 10.], nan_ok=True)
    assert nequip.torch_system_max_forces(forces[:0], ids[:0]) == []


def test_force_guard_preserves_threshold_and_retry_indices():
    state = SimpleNamespace(
        energy=torch.zeros(3),
        forces=torch.tensor([[3., 4., 0.], [0., 0., 0.], [0., 0., -5.], [0., 0., 5.]]),
        system_idx=torch.tensor([2, 1, 0, 0]),
    )
    nequip._check_batch_step(state, 5.)
    nequip._check_batch_step(state, float("inf"))
    with pytest.raises(RuntimeError, match=r"systems \[0, 2\]"):
        nequip._check_batch_step(state, 5. - 1e-9)
    state.forces[0, 0] = torch.nan
    with pytest.raises(RuntimeError, match="Non-finite batch forces"):
        nequip._check_batch_step(state, float("inf"))
    state.energy[2] = torch.inf
    with pytest.raises(RuntimeError, match="Non-finite batch energy"):
        nequip._check_batch_step(state, 1.)


def test_reuse_is_local_to_one_evaluation(monkeypatch):
    monkeypatch.setattr(hull, "load_phase_diagram", lambda path: object())
    monkeypatch.setattr(hull, "make_nequip_batch_relaxer", lambda **kwargs: (None, object(), None, None))
    cfg = hull._ThermoConfig(
        batch_size=32, relax_steps=200, ppd_path="phase.pkl", device="cpu",
        mlip="nequip", nequip_relax_mode="batch", nequip_compile_path="batch.nequip.pt2",
    )

    def new_logger(resources):
        return hull.StabilityLogger(gamma_cfg=None, thermo_cfg=cfg, resources=resources)

    resources = hull.ThermoResources()
    first, second = new_logger(resources), new_logger(resources)
    assert first._thermo_ppd is second._thermo_ppd
    assert first._thermo_batch_relaxer is second._thermo_batch_relaxer
    assert first.thermo_buffers is not second.thermo_buffers
    assert first._thermo_ppd is not new_logger(hull.ThermoResources())._thermo_ppd
    cfg.nequip_max_force_abort = 123.
    assert first._thermo_batch_relaxer is not new_logger(resources)._thermo_batch_relaxer
