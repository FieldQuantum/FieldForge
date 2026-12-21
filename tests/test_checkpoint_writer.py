import json
from threading import Event

import pytest
import torch

from fieldforge.core.common import checkpoint as cp


def fallback(step, loss):
    return cp.build_val_fallback_candidate(step, 1, "dng", loss)


def primary(step, msun):
    return cp.select_primary_candidate_from_sampling(
        False, step, 1, dng_payloads={"sample_ema": {"MSUN": msun}}
    )


@pytest.mark.parametrize("asynchronous", [False, True])
def test_only_new_records_create_snapshots(tmp_path, asynchronous):
    state = cp.BestCkptState()
    built = []

    def build(step):
        built.append(step)
        return {"step": step}

    with cp.CheckpointWriter(asynchronous) as writer:

        def update(candidate, enabled=True):
            return cp.maybe_update_best_ckpt(
                state, candidate, candidate.selection_source == "primary",
                tmp_path, build, enabled, writer,
            )

        assert not update(fallback(1, 0.1), enabled=False)
        assert update(fallback(2, 3.0))
        assert not update(fallback(3, 3.0))
        assert not update(fallback(4, 3.5))
        assert update(fallback(5, 2.0))
        writer.wait()
        assert torch.load(tmp_path / "best.pt")["step"] == 5
        assert update(primary(6, 0.2))
        assert not update(fallback(7, 1.0))
        assert not update(primary(8, 0.1))
        assert update(primary(9, 0.3))

    assert built == [2, 5, 6, 9]
    assert torch.load(tmp_path / "best.pt")["step"] == 9
    meta = json.loads((tmp_path / "best_meta.json").read_text())
    assert meta["step"] == meta["updated_at_step"] == 9
    assert meta["selector_name"] == "sample_ema/MSUN"
    assert meta["selector_value"] == 0.3


@pytest.mark.parametrize("use_primary", [False, True])
def test_resume_keeps_existing_best_only_for_same_run(tmp_path, use_primary):
    candidate = primary(10, 0.4) if use_primary else fallback(10, 1.5)
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    assert cp.maybe_update_best_ckpt(
        cp.BestCkptState(), candidate, use_primary, ckpt_dir, lambda s: {"step": s}, True
    )
    resume = ckpt_dir / "step_0000020.pt"
    state = cp.restore_best_ckpt(ckpt_dir, resume, "dng")
    assert (state.best_primary if use_primary else state.best_fallback) == candidate
    assert not cp.maybe_update_best_ckpt(
        state, fallback(21, 1.9), False, ckpt_dir, pytest.fail, True
    )
    assert cp.restore_best_ckpt(ckpt_dir, None, "dng") == cp.BestCkptState()
    assert cp.restore_best_ckpt(ckpt_dir, tmp_path / "other.pt", "dng") == cp.BestCkptState()
    assert cp.restore_best_ckpt(ckpt_dir, resume, "csp") == cp.BestCkptState()


def test_async_snapshot_is_immutable_and_not_visible_until_complete(tmp_path, monkeypatch):
    started, release = Event(), Event()
    publish = cp._publish_checkpoint

    def slow_write(*args):
        started.set()
        assert release.wait(timeout=10)
        publish(*args)

    monkeypatch.setattr(cp, "_publish_checkpoint", slow_write)
    path = tmp_path / "checkpoints" / "step_0000001.pt"
    path.parent.mkdir()
    live = torch.ones(4)
    with cp.CheckpointWriter(True) as writer:
        try:
            writer.save(path, {"model": live, "optimizer": {"step": live}})
            assert started.wait(timeout=10)
            live.zero_()
            assert cp.resolve_resume(tmp_path) is None
        finally:
            release.set()
    assert cp.resolve_resume(tmp_path) == path
    saved = torch.load(path, mmap=True)
    assert torch.equal(saved["model"], torch.ones(4))
    assert torch.equal(saved["optimizer"]["step"], torch.ones(4))


@pytest.mark.parametrize("asynchronous", [False, True])
def test_disk_error_propagates_and_preserves_previous_file(tmp_path, monkeypatch, asynchronous):
    path = tmp_path / "best.pt"
    torch.save({"step": 3}, path)

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(type(path), "replace", fail)
    with pytest.raises(OSError, match="disk full"), cp.CheckpointWriter(asynchronous) as writer:
        writer.save(path, {"step": 4})
    assert torch.load(path)["step"] == 3
    assert list(tmp_path.iterdir()) == [path]
