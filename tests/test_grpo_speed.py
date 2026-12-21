"""FP32 GRPO paths should agree on the objective and its parameter gradients."""

import copy

import numpy as np
import pytest
import torch

from fieldforge.core.models.fieldforge.model import FieldForgeModel
from fieldforge.rl.grpo import grpo_sampler as sampler
from fieldforge.rl.grpo.grpo_loss import grpo_loss_per_step
from fieldforge.rl.grpo.grpo_repro import validate_resume_args
from fieldforge.rl.grpo.grpo_reward import standardize_reference_amd


def _policy():
    return FieldForgeModel(
        d_model=32, n_heads=4, n_layers=2, vz=94, type_dim=8, coord_pos_mode="rope",
    )


def test_policy_reuse_preserves_kl_gradients_and_step_alignment():
    torch.manual_seed(81)
    policy = _policy()
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    for p in ref.parameters():
        p.add_(0.002)
    pad = torch.tensor([[False, False, True], [False, False, False]])
    traj = sampler.sde_rollout(policy, pad, 8, num_steps=5, eta_type=0.0)
    steps = [0, 2, 4]
    for c in sampler.CHANNELS:
        traj.sigmas[c][2] = 0.0
    old = sampler.subset_per_step_logp_old(traj, steps)
    calls = []
    policy.register_forward_hook(lambda *args: calls.append(1))

    def evaluate(shared):
        policy.zero_grad(set_to_none=True)
        calls.clear()
        means = {} if shared else None
        new, _, _ = sampler.recompute_per_step_logp_with_channels(
            policy, traj, steps, policy_means=means,
        )
        pg = grpo_loss_per_step(new, old, torch.tensor([1.0, -1.0]))
        kl, channels = sampler.transition_kl(
            policy, ref, traj, step_subset=steps, return_by_channel=True, policy_means=means,
        )
        assert kl.mean().item() > 0
        loss = pg["loss"] + 0.5 * kl.mean()
        loss.backward()
        assert all(p.grad is None for p in ref.parameters())
        return loss.detach(), channels, [p.grad for p in policy.parameters()]

    separate = evaluate(False)
    assert len(calls) == len(steps) + len(old)
    shared = evaluate(True)
    assert len(calls) == len(old)
    torch.testing.assert_close(shared[:2], separate[:2], rtol=0, atol=0)
    torch.testing.assert_close(shared[2], separate[2], rtol=2e-5, atol=2e-6)


def test_compiled_block_binding_survives_frozen_reference_copy(monkeypatch):
    model = _policy()
    keys = list(model.state_dict())
    seen = []

    def compile_once(fn, **kwargs):
        def forward(block, *args, **kwargs):
            seen.append(block)
            return fn(block, *args, **kwargs)
        return forward

    monkeypatch.setattr(torch, "compile", compile_once)
    model.trunk.compile_blocks(training_only=False)
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    with torch.no_grad():
        sampler.sde_rollout(ref, torch.zeros(2, 3, dtype=torch.bool), 8, num_steps=1)
    assert seen == list(ref.trunk.blocks)
    assert keys == list(ref.state_dict()) == list(model.state_dict())
    assert not any(p.requires_grad for p in ref.parameters())
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("key", ["reuse_policy_forward", "compile_blocks", "fused_adamw"])
def test_execution_flags_are_strict_on_resume(key):
    validate_resume_args({}, {key: False})
    with pytest.raises(ValueError, match=key):
        validate_resume_args({}, {key: True})


def test_fixed_amd_reference_preserves_order_and_scaling():
    x = np.array([[4., 1.], [1., 1.], [2., 1.]])
    mu, sd, ref = standardize_reference_amd({"b": [x[0], x[1]], "a": [x[2]]})
    np.testing.assert_array_equal(mu, x.mean(0))
    np.testing.assert_array_equal(sd, x.std(0) + 1e-6)
    np.testing.assert_array_equal(ref, (x - mu) / sd)


def test_amd_is_computed_once_per_generated_structure(monkeypatch):
    from pymatgen.core import Lattice, Structure
    from fieldforge.rl.grpo import grpo_amd, grpo_reward

    structures = [
        Structure(Lattice.cubic(a), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        for a in (4, 5, 6)
    ]
    key = grpo_reward.reduced_comp(structures[0])
    reference = {key: [np.array([4.1, 2.0]), np.array([5.1, 2.4])]}
    calls = []

    def descriptor(s, k):
        calls.append(s.lattice.a)
        return np.array([s.lattice.a, 2.0])

    monkeypatch.setattr(grpo_amd, "amd_vector", descriptor)
    monkeypatch.setattr(grpo_reward, "comp_valid_scores", lambda batch: torch.ones(len(batch)))
    kwargs = dict(
        train_reduced={key}, reference_amd=reference, amd_k=2,
        reference_comp=np.zeros((4, 95)), ehull=[0.1, 0.0, 0.2],
    )
    rewards = grpo_reward.compute_rewards(structures, **kwargs)
    assert calls == [4, 5, 6]
    calls.clear()
    cached = grpo_reward.compute_rewards(
        structures, standardized_amd=standardize_reference_amd(reference), **kwargs
    )
    assert calls == [4, 5, 6]
    torch.testing.assert_close(cached, rewards, rtol=0, atol=0)
