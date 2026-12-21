"""Exercise the training optimizations without requiring CUDA or an Inductor build."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler

from fieldforge.core._config import build_parser, config_to_args, load_config, validate_args
from fieldforge.core.common.ema import EMA
from fieldforge.core.common.seeding import seed_dataloader_worker
from fieldforge.core.components.train import (
    _TrainingDataset,
    _collate_training_batch,
    _compile_blocks,
    _wrap_ddp,
)
from fieldforge.core.models.fieldforge.model import FieldForgeModel
from fieldforge.core.models.fieldforge.type_encoding import build_type_encoding
from fieldforge.core.modules.flow import compute_flow_loss


class _RandomDataset:
    def __len__(self):
        return 23

    def __getitem__(self, index):
        return index, torch.rand(()).item(), np.random.rand(), random.random()


@pytest.mark.parametrize("distributed", [False, True])
def test_persistent_worker_rng_matches_fresh_workers(distributed):
    def run(persistent):
        dataset = _RandomDataset()
        sampler = DistributedSampler(dataset, 2, 1, seed=123) if distributed else None
        loader = DataLoader(
            _TrainingDataset(dataset) if persistent else dataset,
            sampler=sampler,
            shuffle=sampler is None,
            generator=None if distributed else torch.Generator().manual_seed(123),
            num_workers=2,
            persistent_workers=persistent,
            worker_init_fn=seed_dataloader_worker,
            collate_fn=list,
            timeout=30,
            batch_size=3,
            drop_last=True,
        )
        batches = []
        for epoch in range(3):
            if sampler is not None:
                sampler.set_epoch(epoch)
            if persistent and epoch:
                loader.dataset.next_epoch(loader.generator)
            batches.extend(loader)
        return batches, torch.get_rng_state()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        expected = run(False)
        torch.manual_seed(123)
        actual = run(True)
    assert expected[0] == actual[0]
    assert torch.equal(expected[1], actual[1])


def test_ema_rebinds_after_loading():
    model = torch.nn.Linear(2, 2)
    ema = EMA(model, decay=0.9)
    ema.update(model)
    state = {k: torch.ones_like(v) for k, v in ema.shadow.items()}
    ema.load_state_dict(state)
    for _ in range(2):
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.add_(1)
                state[name].mul_(ema.decay).add_(param, alpha=1 - ema.decay)
        ema.update(model)
        assert all(torch.equal(t, ema.shadow[k]) for k, t in state.items())


@pytest.mark.parametrize("atoms", [[1, 2, 3], [6, 8, 0]])
def test_mirage_indices_match_boolean_assignment(atoms):
    z = torch.tensor(atoms)
    item = dict(
        mp_id="x",
        A0=z,
        F1=torch.zeros(3, 3),
        Y1=torch.zeros(6),
        pad_mask=z == 0,
        num_atoms=int((z != 0).sum()),
    )
    encoding = build_type_encoding("subatomic_tokenizer_pca_16", 94)
    batch = _collate_training_batch([item, item], encoding=encoding, mirage=True)
    emb = torch.randn(16, requires_grad=True)
    actual = batch["type_clean"]
    expected = actual.clone()
    actual[tuple(batch["mirage_indices"])] = emb
    expected[batch["pad_mask"]] = emb
    assert torch.equal(actual, expected)
    grad = torch.randn_like(actual)
    assert torch.equal(
        torch.autograd.grad(actual, emb, grad)[0],
        torch.autograd.grad(expected, emb, grad)[0],
    )


@pytest.mark.parametrize("mode", ["frac_mse", "cart_metric_vnorm_com"])
def test_empty_masks_have_zero_token_loss(mode):
    pred = {"type": torch.ones(2, 3, 16), "frac": torch.ones(2, 3, 3), "lat": torch.zeros(2, 6)}
    losses = compute_flow_loss(
        pred,
        {k: torch.zeros_like(v) for k, v in pred.items()},
        pred["lat"],
        torch.ones(2, 3, dtype=torch.bool),
        {"A": 2, "F": 50, "Y": 20},
        lat_t_white=pred["lat"],
        t=torch.zeros(2),
        lat_stats=None,
        num_atoms=torch.ones(2),
        coord_loss_mode=mode,
    )
    assert losses["loss_a"] == losses["loss_f"] == 0


@pytest.mark.parametrize(
    "recipe,steps,lr,warmup,interval",
    [("dng", 2_500_000, 2e-4, 2000, 50_000), ("sft_dng", 50_000, 3e-5, 1000, 5000)],
)
def test_training_recipe_and_fast_overrides(recipe, steps, lr, warmup, interval):
    configs = Path(__file__).resolve().parents[1] / "configs/train"
    original = load_config(configs / f"{recipe}.yaml")
    fast = load_config(configs / f"{recipe}_fast.yaml")
    parser = build_parser()
    args = config_to_args(original, parser)
    validate_args(args, parser)
    assert original["launcher"]["nproc_per_node"] == 2
    assert args.batch_size == 64
    assert (args.max_steps, args.lr, args.lr_warmup_steps) == (steps, lr, warmup)
    assert args.val_every == 500 and args.ckpt_every == interval
    assert args.seed == 123 and args.bf16 and args.skip_nonfinite_step == "true"
    assert not (args.compile or args.compile_blocks or args.fused_adamw)
    # Acceleration must inherit all training and evaluation settings.
    assert fast.pop("output_dir") != original.pop("output_dir")
    assert fast.pop("wandb_name") != original.pop("wandb_name")
    assert fast["optim"].pop("compile_blocks") is True
    assert fast["optim"].pop("fused_adamw") is True
    assert fast == original


def test_ddp_syncs_fixed_buffers_only_at_construction(monkeypatch):
    model = FieldForgeModel(
        d_model=32, n_heads=4, n_layers=2, vz=94, coord_pos_mode="rope",
        lattice_embed_mode="rff", use_distance_bias=True, use_edge_bias=True,
    )
    initial = {name: buf.clone() for name, buf in model.named_buffers()}
    assert "lattice_embed.proj" in initial and "trunk.rope_omega" in initial

    class Wrapper:
        def __init__(self, module, device_ids, broadcast_buffers=True):
            assert module is model and device_ids == [1]
            assert broadcast_buffers  # Keep the initial sync of random projections.
            self.broadcast_buffers = broadcast_buffers

    monkeypatch.setattr("fieldforge.core.components.train.DDP", Wrapper)
    assert not _wrap_ddp(model, 1).broadcast_buffers
    model.train()
    model(torch.randn(2, 3, 95), torch.rand(2, 3, 3), torch.rand(2, 6), None, torch.rand(2))
    for name, buf in model.named_buffers():
        assert torch.equal(buf, initial[name]), name


def test_fast_config_and_block_compilation(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    parser = build_parser()
    args = config_to_args(load_config(root / "configs/train/dng_fast.yaml"), parser)
    validate_args(args, parser)
    assert args.compile_blocks and args.fused_adamw and not args.compile
    assert args.batch_size == 64 and args.n_layers == 14
    args.compile = True
    with pytest.raises(SystemExit):
        validate_args(args, parser)

    model = FieldForgeModel(d_model=32, n_heads=4, n_layers=2, vz=94, coord_pos_mode="rope")
    inputs = (torch.randn(2, 3, 95), torch.rand(2, 3, 3), torch.rand(2, 6))
    t = torch.rand(2)
    expected = model(*inputs, torch.zeros(2, 3, dtype=torch.bool), t)
    keys = list(model.state_dict())
    calls = []

    def compile_once(fn, **kwargs):
        def run(block, *args, **kw):
            calls.append(block)
            return fn(block, *args, **kw)

        return run

    monkeypatch.setattr(torch, "compile", compile_once)
    _compile_blocks(model)
    out = model(*inputs, None, t)
    for k in expected:
        torch.testing.assert_close(out[k], expected[k])
    with torch.no_grad():
        model(*inputs, None, t)
    model.eval()(*inputs, None, t)
    assert calls == list(model.trunk.blocks)
    assert list(model.state_dict()) == keys


def test_csp_fast_preserves_mp20_recipe():
    configs = Path(__file__).resolve().parents[1] / "configs/train"
    original = load_config(configs / "csp_mp20.yaml")
    fast = load_config(configs / "csp_mp20_fast.yaml")
    parser = build_parser()
    args = config_to_args(fast, parser)
    validate_args(args, parser)
    assert args.csp and args.compile and not args.compile_blocks
    assert args.compile_mode == "reduce-overhead"
    assert args.async_ckpt and args.fused_adamw and args.share_train_edge_features
    assert args.batch_size * fast["launcher"]["nproc_per_node"] == 256
    assert fast.pop("output_dir") != original.pop("output_dir")
    assert fast.pop("wandb_name") != original.pop("wandb_name")
    assert fast["optim"].pop("fused_adamw") is True
    assert fast["optim"].pop("share_train_edge_features") is True
    assert fast["checkpoint"].pop("async_ckpt") is True
    assert original == fast


@pytest.mark.parametrize("fusion", ["concat", "metric", "film"])
def test_shared_gem_features_match_per_layer_forward_and_gradients(fusion):
    from fieldforge.core.models.fieldforge.gem import GeometryEnhancementModule

    torch.manual_seed(125)
    layers = torch.nn.ModuleList(
        GeometryEnhancementModule(
            n_heads=2, use_distance_bias=True, use_edge_bias=True,
            edge_bias_fusion=fusion, edge_bias_hidden_dim=8,
        )
        for _ in range(2)
    )
    # The last projection is zero at initialization, which would hide edge errors.
    with torch.no_grad():
        for layer in layers:
            layer.edge_bias_mlp[-1].weight.normal_()
            if fusion == "film":
                layer.edge_film_mlp[-1].weight.normal_()
    coords = torch.rand(2, 4, 3)
    lattice = 0.1 * torch.randn(2, 6)
    kwargs = dict(
        t_sigma=torch.tensor([0.4, 0.7]), seq_len=5,
        pad_mask=torch.tensor([[False] * 5, [False] * 3 + [True, False]]),
    )

    def run(shared):
        features = layers[0].compute_geometry_features(coords, lattice) if shared else None
        biases = torch.stack([
            layer.forward_from_features(features, coords_len=4, **kwargs)
            if shared else layer(coords, lattice, **kwargs)
            for layer in layers
        ])
        grads = torch.autograd.grad(biases.square().sum(), tuple(layers.parameters()))
        return biases, grads

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


def test_csp_performance_options_are_opt_in(monkeypatch):
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook

    from fieldforge.core._config import apply_overrides

    configs = Path(__file__).resolve().parents[1] / "configs/train"
    cfg = load_config(configs / "csp_mp20_fast.yaml")
    parser = build_parser()
    args = config_to_args(cfg, parser)
    assert args.csp_match_workers == 1 and not args.ddp_bf16_compress
    cfg = apply_overrides(cfg, ["optim.ddp_bf16_compress=true", "sampling.csp_match_workers=4"])
    args = config_to_args(cfg, parser)
    validate_args(args, parser)
    assert args.csp_match_workers == 4 and args.ddp_bf16_compress

    class Wrapper:
        def __init__(self, module, device_ids):
            self.hooks = []

        def register_comm_hook(self, state, hook):
            self.hooks.append((state, hook))

    monkeypatch.setattr("fieldforge.core.components.train.DDP", Wrapper)
    model = torch.nn.Linear(2, 2)
    assert not _wrap_ddp(model, 0).hooks
    assert _wrap_ddp(model, 0, bf16_compress=True).hooks == [(None, bf16_compress_hook)]
    args.csp_match_workers = 0
    with pytest.raises(SystemExit):
        validate_args(args, parser)


def test_csp_pool_preserves_serial_metrics_with_invalid_structures():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from pymatgen.core import Lattice, Structure

    from fieldforge.core.metrics.csp import RecEval

    structure = Structure(Lattice.cubic(4), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    shifted = structure.copy()
    shifted.translate_sites([1], [0.01, 0.0, 0.0])
    ref = SimpleNamespace(valid=True, structure=structure)
    pred = SimpleNamespace(valid=True, structure=shifted)
    missing = SimpleNamespace(valid=False)
    evaluator = RecEval([missing, pred, ref, ref], [ref, ref, ref, missing])
    expected = evaluator.get_metrics()
    assert expected["match_rate"] == 0.5 and expected["rms_dist"] > 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert evaluator.get_match_rate_and_rms(pool) == expected


def test_csp_preserve_changes_only_matching_and_checkpoint_io():
    configs = Path(__file__).resolve().parents[1] / "configs/train"
    original = load_config(configs / "csp_mp20.yaml")
    preserve = load_config(configs / "csp_mp20_preserve.yaml")
    parser = build_parser()
    args = config_to_args(preserve, parser)
    validate_args(args, parser)
    assert args.csp and args.compile and args.compile_mode == "reduce-overhead"
    assert not (args.share_train_edge_features or args.fused_adamw or args.ddp_bf16_compress)
    assert (args.sample_frequency, args.sample_count, args.rf_num_steps) == (5000, 2048, 150)
    assert args.async_ckpt and args.csp_match_workers == 4
    assert preserve.pop("output_dir") != original.pop("output_dir")
    assert preserve.pop("wandb_name") != original.pop("wandb_name")
    assert preserve["sampling"].pop("csp_match_workers") == 4
    assert preserve["checkpoint"].pop("async_ckpt") is True
    assert original == preserve


def test_csp_gradient_updates_keep_per_layer_geometry_after_sampling(monkeypatch):
    from fieldforge.core.models.fieldforge.gem import GeometryEnhancementModule

    torch.manual_seed(3)
    model = FieldForgeModel(
        d_model=32, n_heads=4, n_layers=2, vz=94, coord_pos_mode="rope",
        gem_per_layer=True, use_edge_bias=True, use_distance_bias=True,
    ).train()
    calls = []
    encode = GeometryEnhancementModule._compute_edge_features

    def record(layer, *args, **kwargs):
        calls.append(layer)
        return encode(layer, *args, **kwargs)

    monkeypatch.setattr(GeometryEnhancementModule, "_compute_edge_features", record)
    inputs = (
        torch.randn(2, 3, 95), torch.rand(2, 3, 3), torch.rand(2, 6),
        torch.zeros(2, 3, dtype=torch.bool), torch.rand(2),
    )
    layers = list(model.trunk.gems)
    model(*inputs)
    assert calls == layers
    calls.clear()
    # Training-time sampling uses no_grad without switching the module to eval.
    with torch.no_grad():
        model(*inputs)
    assert calls == layers[:1]
    calls.clear()
    model(*inputs)
    assert calls == layers
    calls.clear()
    model.trunk.share_train_edge_features = True
    model(*inputs)
    assert calls == layers[:1]
