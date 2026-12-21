"""Integration tests: run each of the README's reproduction paths once -- tiny model,
24 synthetic MP-20 structures, CPU.

Invokes every entrypoint verbatim as the README describes, using only ``--set`` to shrink the
scale: SFT subset building (build_sft_subset), PT (configs/train/dng.yaml) → SFT warm start
(sft_dng.yaml, trained on the freshly built subset with ``init_from`` pointing at the PT ckpt),
CSP (csp_mp20.yaml), eval (configs/eval/dng.yaml, ``thermo_count=0`` so NequIP is not needed),
sample, RL (two GRPO iterations, NequIP and AMD replaced by stubs). It watches only the
entrypoints: it has happened that every component test was green while an entrypoint crashed
on startup (stale provenance source-file manifest, log Tee missing ``fileno``).

``uv run pytest tests/ -q``, about 3 minutes, dominated by each subprocess importing
torch / pymatgen. Subprocesses always get ``CUDA_VISIBLE_DEVICES=""``: the training entrypoint
picks cuda on its own, and what is wanted here is the CPU path that is the same on any machine.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

pmg = pytest.importorskip("pymatgen.core")

REPO = Path(__file__).resolve().parents[1]

ELEMENTS = [
    "Fe", "Cu", "Ni", "Al", "Ti", "Mg", "Na", "K", "Ca", "Zn", "Ag", "Au",
    "Li", "Si", "Ge", "Sn", "Pb", "Ga", "In", "Sr", "Ba", "Cr", "Mn", "Co",
]

# Shrink the shipped recipes to a scale that finishes in tens of seconds on CPU; key names must
# be written under the group they live in inside the config (group names do not become part of
# the flag name when flattening, so a top-level d_model would collide with model.d_model).
TINY_MODEL = {
    "data.num_workers": 0,
    "model.d_model": 32,
    "model.n_heads": 4,
    "model.n_layers": 1,
    "model.edge_bias_hidden_dim": 16,
    "model.edge_bias_n_rbf": 4,
    "model.edge_bias_n_freqs": 2,
    "model.coord_n_freqs": 4,
    "optim.batch_size": 4,
    "optim.bf16": "false",
    "optim.lr_warmup_steps": 2,
    "sampling.sample_frequency": 0,
    "checkpoint.best_ckpt": "false",
    "checkpoint.ckpt_every": 0,
    "log.log_every": 4,
    "log.val_every": 10,
    "log.val_batches": 1,
    "launcher.nproc_per_node": 1,
    "no_wandb": "true",
}


def _fieldforge(*argv: object, **overrides: object) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "fieldforge.core._cli", *map(str, argv)]
    for key, value in overrides.items():
        cmd += ["--set", f"{key}={value}"]
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": os.pathsep.join(p for p in (str(REPO / "src"), os.environ.get("PYTHONPATH", "")) if p),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, (
        f"exit {proc.returncode}: {' '.join(cmd)}\n--- stdout tail ---\n{proc.stdout[-3000:]}"
        f"\n--- stderr tail ---\n{proc.stderr[-3000:]}"
    )
    return proc


def _load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _structure(i: int, el: str):
    from pymatgen.core import Lattice, Structure

    a = 3.0 + 0.1 * i
    if i % 3 == 0:
        return Structure(Lattice.cubic(a), [el, el], [[0, 0, 0], [0.5, 0.5, 0.5]])
    if i % 3 == 1:
        return Structure(
            Lattice.tetragonal(a, 1.3 * a), [el, "O", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.25], [0.5, 0.5, 0.75]],
        )
    return Structure(
        Lattice.hexagonal(a, 1.6 * a), [el, el, "N", "N"],
        [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75], [1 / 3, 2 / 3, 0.75], [2 / 3, 1 / 3, 0.25]],
    )


@pytest.fixture(scope="session")
def tiny_mp20(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """24 rows in MP-20 format (2-4 atoms, a mix of cubic/tetragonal/hexagonal), columns as in ``fieldforge download mp20``."""
    from pymatgen.io.cif import CifWriter

    root = tmp_path_factory.mktemp("data") / "mp20"
    raw = root / "raw"
    raw.mkdir(parents=True)
    rows = []
    for i, el in enumerate(ELEMENTS):
        s = _structure(i, el)
        rows.append({
            "material_id": f"mp-{i}", "formation_energy_per_atom": -0.1 * i, "band_gap": 0.0,
            "pretty_formula": s.composition.reduced_formula, "e_above_hull": 0.01 * (i % 5),
            "elements": str(sorted({sp.symbol for sp in s.species})), "cif": str(CifWriter(s)),
            "spacegroup.number": 229,
        })
    df = pd.DataFrame(rows)
    df.to_csv(raw / "train.csv", index=False)
    df.iloc[:6].to_csv(raw / "val.csv", index=False)
    df.iloc[6:12].to_csv(raw / "test.csv", index=False)
    return root


SFT_SUBSET_IDS = ["mp-0", "mp-2", "mp-4", "mp-6", "mp-8", "mp-10", "mp-12", "mp-14"]


@pytest.fixture(scope="session")
def tiny_sft_subset(tiny_mp20: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The README's SFT data step: build_sft_subset materializes, from an id list, a subset laid out like data/mp20."""
    root = tmp_path_factory.mktemp("sft") / "mp20_sft"
    ids = root.parent / "ids.txt"
    ids.write_text("\n".join(SFT_SUBSET_IDS) + "\n")
    cmd = [
        sys.executable, "-m", "fieldforge.core.datasets.build_sft_subset",
        "--input", str(tiny_mp20 / "raw" / "train.csv"), "--ids-file", str(ids),
        "--output", str(root / "selection.csv"), "--dataset-root", str(root), "--jobs", "1",
    ]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(REPO / "src"), os.environ.get("PYTHONPATH", "")) if p)}
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return root


def test_sft_subset_builder_materializes_dataset(tiny_mp20: Path, tiny_sft_subset: Path) -> None:
    train = pd.read_csv(tiny_sft_subset / "raw" / "train.csv")

    assert sorted(train.material_id) == sorted(SFT_SUBSET_IDS)
    for split in ("val", "test"):
        assert (tiny_sft_subset / "raw" / f"{split}.csv").read_bytes() == (tiny_mp20 / "raw" / f"{split}.csv").read_bytes()
    assert (tiny_sft_subset / "selection.csv").is_file()


@pytest.fixture(scope="session")
def tiny_pt_run(tiny_mp20: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """PT: train the shipped DNG recipe for 12 steps; its checkpoint is reused by SFT / eval / sample / RL."""
    out = tmp_path_factory.mktemp("runs") / "pt"
    _fieldforge(
        "train", "-c", "configs/train/dng.yaml",
        **{**TINY_MODEL, "checkpoint.best_ckpt": "true", "checkpoint.ckpt_every": 10,
           "checkpoint.extra_ckpt_steps": "[7,10]",
           "data.data_root": tiny_mp20, "max_steps": 12, "output_dir": out},
    )
    return out


def test_pt_training_writes_final_checkpoint(tiny_pt_run: Path) -> None:
    ckpt = _load(tiny_pt_run / "checkpoints" / "final.pt")

    assert ckpt["step"] == 12
    assert ckpt["type_encoding"] == "subatomic_tokenizer_pca_16"
    assert ckpt["element_codebook"].shape == (94, 16)
    assert ckpt["model_args"]["d_model"] == 32
    assert {"model_state_dict", "ema_state_dict", "rng_state"} <= set(ckpt)
    assert (tiny_pt_run / "train.log").is_file()


def test_dng_async_saves_match_at_validation_step(tiny_pt_run: Path) -> None:
    directory = tiny_pt_run / "checkpoints"
    assert _load(directory / "step_0000007.pt")["step"] == 7
    periodic = _load(directory / "step_0000010.pt")
    best = _load(directory / "best.pt")
    meta = json.loads((directory / "best_meta.json").read_text())
    assert best["model_args"]["async_ckpt"]
    assert periodic["step"] == best["step"] == meta["step"] == 10
    assert meta["selector_name"] == "val_loss"
    # Validation consumes RNG, but does not update the model or optimizer.
    for key in ("model_state_dict", "ema_state_dict", "optimizer_state_dict", "element_codebook"):
        torch.testing.assert_close(periodic[key], best[key], rtol=0, atol=0)


@pytest.fixture
def donor_with_distinct_codebook(tiny_pt_run: Path, tmp_path: Path) -> Path:
    # Simulate a different PCA sign convention on the training host.
    ckpt = _load(tiny_pt_run / "checkpoints" / "final.pt")
    ckpt["element_codebook"][:, 0].neg_()
    path = tmp_path / "donor.pt"
    torch.save(ckpt, path)
    return path


def test_fresh_training_with_saved_codebook(tiny_mp20, donor_with_distinct_codebook, tmp_path):
    out = tmp_path / "fresh"
    table = _load(donor_with_distinct_codebook)["element_codebook"]
    table_path = tmp_path / "table.pt"
    torch.save(table, table_path)
    _fieldforge(
        "train", "-c", "configs/train/dng.yaml", **TINY_MODEL,
        **{"checkpoint.initial_codebook": table_path, "data.data_root": tiny_mp20,
           "max_steps": 2, "output_dir": out},
    )
    ckpt = _load(out / "checkpoints" / "final.pt")
    assert ckpt["step"] == 2
    assert torch.equal(ckpt["element_codebook"], table)
    assert not ckpt["model_args"]["init_from"] and not ckpt["model_args"]["resume"]


def test_resume_preserves_codebook(tiny_mp20, donor_with_distinct_codebook, tmp_path):
    out = tmp_path / "resumed"
    _fieldforge(
        "train", "-c", "configs/train/dng.yaml", **TINY_MODEL,
        **{"resume": donor_with_distinct_codebook, "data.data_root": tiny_mp20,
           "max_steps": 13, "output_dir": out},
    )
    ckpt = _load(out / "checkpoints" / "final.pt")
    assert ckpt["step"] == 13
    assert torch.equal(ckpt["element_codebook"], _load(donor_with_distinct_codebook)["element_codebook"])


def test_sft_warm_starts_from_pt_checkpoint(
    tiny_mp20: Path, tiny_sft_subset: Path, donor_with_distinct_codebook: Path, tmp_path: Path
) -> None:
    donor = donor_with_distinct_codebook
    out = tmp_path / "sft"

    # The subset is a brand-new data directory: no preprocessing cache, so training preprocesses
    # on the fly (exercising the import path that runs after the Tee is installed).
    proc = _fieldforge(
        "train", "-c", "configs/train/sft_dng.yaml", **TINY_MODEL,
        **{"init_from": donor, "data.data_root": tiny_sft_subset, "data.metrics_data_root": tiny_mp20,
           "max_steps": 8, "output_dir": out},
    )

    assert "[init_from] donor step 12" in proc.stdout
    ckpt = _load(out / "checkpoints" / "final.pt")
    assert ckpt["step"] == 8
    assert ckpt["model_args"]["init_from"] == str(donor)
    donor_ckpt = _load(donor)
    assert torch.equal(ckpt["element_codebook"], donor_ckpt["element_codebook"])
    donor_state = donor_ckpt["model_state_dict"]
    assert any(not torch.equal(donor_state[k], v) for k, v in ckpt["model_state_dict"].items())


def test_csp_training_writes_final_checkpoint(tiny_mp20: Path, tmp_path: Path) -> None:
    out = tmp_path / "csp"

    proc = _fieldforge(
        "train", "-c", "configs/train/csp_mp20.yaml", **TINY_MODEL,
        **{"optim.compile": "false", "data.data_root": tiny_mp20, "max_steps": 8, "output_dir": out},
    )

    assert "CSP mode" in proc.stdout
    ckpt = _load(out / "checkpoints" / "final.pt")
    assert ckpt["step"] == 8
    assert ckpt["model_args"]["csp"] is True
    assert ckpt["type_encoding"] == "atomic_number"
    assert torch.equal(ckpt["element_codebook"], torch.eye(94, 95))


def test_eval_dng_runs_without_thermo_backend(tiny_mp20: Path, tiny_pt_run: Path, tmp_path: Path) -> None:
    _fieldforge(
        "eval", "-c", "configs/eval/dng.yaml", "--ckpt", tiny_pt_run / "checkpoints" / "final.pt",
        num_samples=8, rf_num_steps=4, thermo_count=0, compute_wasserstein="false",
        data_root=tiny_mp20, report_dir=tmp_path / "eval", run_name="smoke", device="cpu",
    )

    report = json.loads((tmp_path / "eval" / "smoke" / "metrics.json").read_text())
    assert report["meta"]["num_samples"] == 8
    assert report["meta"]["sample_mode"] == "ema"
    assert "valid_rate" in report["metrics"]


def test_sample_cli_exports_structures(tiny_mp20: Path, tiny_pt_run: Path, tmp_path: Path) -> None:
    _fieldforge(
        "sample", "-c", "configs/eval/dng.yaml", "--ckpt", tiny_pt_run / "checkpoints" / "final.pt",
        num_samples=4, output_dir=tmp_path / "sample", device="cpu", data_root=tiny_mp20,
    )

    summary = json.loads((tmp_path / "sample" / "summary.json").read_text())
    assert summary["results"]["num_samples_generated"] == 4
    assert (tmp_path / "sample" / "samples.pt").is_file()


class _FakeRelaxer:
    """Stand-in for NequIP: returns structures unchanged; e_hull is given by ``_fake_ehull`` from the atom count."""

    def relax_many(self, structures, *, steps, verbose=False):
        return [{"final_structure": s, "trajectory": None} for s in structures]

    def relax(self, structure, *, steps, verbose=False):
        return {"final_structure": structure, "trajectory": None}


def _fake_stability_logger(*args, **kwargs):
    relaxer = _FakeRelaxer()
    return SimpleNamespace(
        _thermo_batch_relaxer=relaxer, _thermo_relaxer=relaxer,
        _thermo_ppd=None, _thermo_mp2020_compat=None,
    )


def _fake_ehull(logger, relaxation, guard_config=None):
    structure = relaxation["final_structure"]
    return float(0.02 * len(structure)) if structure is not None else float("nan")


def _fake_amd_vector(structure, k=100):
    if structure is None:
        return None
    rng = torch.Generator().manual_seed(zlib.crc32(structure.composition.reduced_formula.encode()))
    return torch.rand(k, generator=rng).numpy()


@pytest.mark.parametrize("smoke,reuse", [(True, False), (False, False), (False, True)])
def test_rl_grpo_runs_two_iterations_with_stubbed_rewards(
    tiny_mp20: Path, donor_with_distinct_codebook: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys, smoke: bool, reuse: bool,
) -> None:
    import fieldforge.rl.grpo.grpo_amd as grpo_amd
    import fieldforge.rl.train_rf_grpo as trainer

    out = tmp_path / "rl"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(trainer, "make_stability_logger", _fake_stability_logger)
    monkeypatch.setattr(trainer, "_ehull_from_relaxation", _fake_ehull)
    monkeypatch.setattr(grpo_amd, "amd_vector", _fake_amd_vector)
    options = ["--smoke"] if smoke else [
        "--max_iters", "2", "--ckpt_every", "2",
        "--save_best_checkpoints", "true", "--save_training_state", "true",
    ]
    if reuse:
        options.extend(["--reuse_policy_forward", "--ref_refresh_every", "1"])
    monkeypatch.setattr(sys, "argv", [
        "train_rf_grpo.py", "--base_ckpt", str(donor_with_distinct_codebook),
        "--data_root", str(tiny_mp20), "--dataset_name", "mp20", "--output_dir", str(out),
        "--batch_size", "4", "--num_steps", "4", *options,
        "--nequip_compile_path", "unused-by-stub", "--thermo_ppd", "unused-by-stub",
    ])

    trainer.main()

    if smoke:
        assert "[grpo] SMOKE OK" in capsys.readouterr().out
    else:
        expected = _load(donor_with_distinct_codebook)["element_codebook"]
        directory = out / "checkpoints"
        if reuse:
            state = _load(directory / "training_state_latest.pt")
            torch.testing.assert_close(state["model_state_dict"], state["ref_state_dict"])
        candidates = list((directory / "online_candidates").glob("*.pt"))
        assert candidates
        for path in [directory / "iter_000002.pt", directory / "training_state_latest.pt", *candidates]:
            assert torch.equal(_load(path)["element_codebook"], expected)
    assert (out / "run_config.json").is_file()
    assert len((out / "diagnostics.jsonl").read_text().splitlines()) == 2
