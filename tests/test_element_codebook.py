"""Regression tests for moving a checkpoint between machines."""

import pytest
import torch

from fieldforge.core.common.checkpoint import (
    build_model_from_ckpt,
    type_encoding_fields,
    type_encoding_from_ckpt,
)
from fieldforge.core.datasets.mp20_tokens import VZ
from fieldforge.core.models.fieldforge import type_encoding


@pytest.mark.parametrize(
    "name",
    [
        "atomic_number",
        "subatomic_tokenizer_raw",
        "subatomic_tokenizer_pca_8",
        "subatomic_tokenizer_pca_16",
        "subatomic_tokenizer_pca_24",
    ],
)
def test_checkpoint_never_refits_element_vectors(name, tmp_path, monkeypatch):
    original = type_encoding.build_type_encoding(name, VZ)
    fields = type_encoding_fields(original)
    path = tmp_path / "model.pt"
    torch.save({**fields, "model_args": {"d_model": 32, "n_heads": 4, "n_layers": 1}}, path)

    def forbid_refit(*args, **kwargs):
        pytest.fail("Loading a saved codebook must not compute descriptors or PCA")

    monkeypatch.setattr(type_encoding, "_build_subatomic_tokenizer_descriptor_table", forbid_refit)
    monkeypatch.setattr(torch.linalg, "eigh", forbid_refit)
    model, restored = build_model_from_ckpt(torch.load(path, weights_only=True))
    assert model.type_dim == original.type_dim
    assert torch.equal(restored.snap_table, original.snap_table)
    z = torch.arange(VZ + 1).unsqueeze(0)
    pad = z == 0
    vectors = original.encode_from_A0(z, pad)
    assert torch.equal(restored.encode_from_A0(z, pad), vectors)
    assert torch.equal(restored.decode_logits_to_A0(vectors, pad), z)
    mirage = -vectors[0, 1]
    vectors[0, 0] = mirage
    assert torch.equal(restored.decode_logits_with_mirage(vectors, mirage), z)


def test_legacy_checkpoint_warns_and_can_be_resaved():
    legacy = {"model_args": {"type_encoding": "subatomic_tokenizer_pca"}}
    with pytest.warns(RuntimeWarning, match="no element_codebook"):
        encoding = type_encoding_from_ckpt(legacy, expected="subatomic_tokenizer_pca_24")
    restored = type_encoding_from_ckpt(type_encoding_fields(encoding))
    assert torch.equal(restored.z_to_enc, encoding.z_to_enc)


def test_invalid_codebook_never_falls_back_to_local_fit():
    fields = type_encoding_fields(type_encoding.build_type_encoding("subatomic_tokenizer_pca_16", VZ))
    table = fields["element_codebook"]
    for invalid in (None, table.double(), table[:-1], table[:, :8], table * torch.nan, table * 0):
        with pytest.raises(ValueError, match="element_codebook"):
            type_encoding_from_ckpt({**fields, "element_codebook": invalid})
    with pytest.raises(ValueError, match="type_dim"):
        type_encoding_from_ckpt({**fields, "type_dim": 8})
    with pytest.raises(ValueError, match="type_encoding"):
        type_encoding_from_ckpt(fields, expected="atomic_number")


def test_pretraining_table_alias_preserves_original_basis():
    fields = type_encoding_fields(type_encoding.build_type_encoding("subatomic_tokenizer_pca_16", VZ))
    saved = fields.pop("element_codebook")
    fields["type_encoding_table"] = -saved
    restored = type_encoding_from_ckpt(fields)
    assert torch.equal(restored.snap_table, -saved)
    with pytest.raises(ValueError, match="Conflicting"):
        type_encoding_from_ckpt({**fields, "element_codebook": saved})
