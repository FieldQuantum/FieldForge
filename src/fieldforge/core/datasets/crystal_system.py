"""Map space-group numbers (1-230) to the 7 crystal systems.

Used as a coarse symmetry conditioning signal for the RF model. The class
index convention reserves 0 for a null/unconditional class (so CFG dropout
can zero it out); the seven crystal systems occupy indices 1..7.
"""

# Index 0 = null/uncond, 1..7 = the seven crystal systems.
CRYSTAL_SYSTEM_NAMES = (
    "null",
    "triclinic",
    "monoclinic",
    "orthorhombic",
    "tetragonal",
    "trigonal",
    "hexagonal",
    "cubic",
)

NUM_CRYSTAL_SYSTEM_CLASSES = len(CRYSTAL_SYSTEM_NAMES)  # 8

# Upper space-group number (inclusive) of each crystal system, in order.
_SYSTEM_UPPER_BOUNDS = (
    (2, 1),  # triclinic
    (15, 2),  # monoclinic
    (74, 3),  # orthorhombic
    (142, 4),  # tetragonal
    (167, 5),  # trigonal
    (194, 6),  # hexagonal
    (230, 7),  # cubic
)


# MP20 training-split marginal over the 7 crystal systems (index 0 -> system 1
# triclinic, ..., index 6 -> system 7 cubic). Computed from
# sg_labels_train_symprec0.1.pt. Used as the default sampling prior so DNG
# generation can draw a crystal-system label without loading the dataset.
MP20_CRYSTAL_SYSTEM_MARGINAL = (
    0.042229,  # triclinic
    0.149532,  # monoclinic
    0.194266,  # orthorhombic
    0.167219,  # tetragonal
    0.112831,  # trigonal
    0.105350,  # hexagonal
    0.228572,  # cubic
)


def sample_crystal_systems(
    n: int,
    probs=MP20_CRYSTAL_SYSTEM_MARGINAL,
    generator=None,
    device=None,
):
    """Draw n crystal-system class labels (1..7) from a categorical prior.

    Args:
        n: number of labels to draw.
        probs: length-7 probabilities over systems 1..7 (need not be normalized).
        generator: optional torch.Generator for reproducibility.
        device: optional device for the returned tensor.

    Returns:
        Long tensor of shape (n,) with values in 1..7.
    """
    import torch

    # multinomial requires the input weights and the generator to live on the
    # same device. Train-time sampling passes a cuda generator, so place the
    # weights on the generator's device (falling back to the requested device).
    target_device = device
    if target_device is None and generator is not None:
        target_device = generator.device
    weights = torch.as_tensor(probs, dtype=torch.float32)
    if target_device is not None:
        weights = weights.to(target_device)
    idx = torch.multinomial(weights, n, replacement=True, generator=generator)
    cs = (idx + 1).to(dtype=torch.long)
    if device is not None:
        cs = cs.to(device)
    return cs


def load_crystal_system_labels(csv_path: str, mp_ids) -> list[int]:
    """Look up the crystal-system class (1..7) for each mp_id from a raw CSV.

    Keys by ``material_id`` against the ``spacegroup.number`` column, so the
    result is robust to any item filtering / nmax reordering (unlike relying on
    positional alignment with a precomputed sg_labels tensor).

    Args:
        csv_path: path to a raw MP20 CSV with ``material_id`` and
            ``spacegroup.number`` columns.
        mp_ids: iterable of material ids (in the desired output order).

    Returns:
        list of crystal-system class indices (1..7), one per mp_id.

    Raises:
        KeyError: if any requested mp_id is absent from the CSV.
    """
    import pandas as pd

    df = pd.read_csv(csv_path, usecols=["material_id", "spacegroup.number"])
    sg_by_id = dict(zip(df["material_id"], df["spacegroup.number"]))
    out = []
    for mp_id in mp_ids:
        if mp_id not in sg_by_id:
            raise KeyError(f"mp_id {mp_id!r} not found in {csv_path}")
        out.append(sg_number_to_crystal_system(int(sg_by_id[mp_id])))
    return out


def sg_number_to_crystal_system(sg: int) -> int:
    """Return the crystal-system class index (1..7) for a space-group number.

    Args:
        sg: International space-group number, 1..230.

    Returns:
        Crystal-system class index in 1..7 (see CRYSTAL_SYSTEM_NAMES).

    Raises:
        ValueError: if sg is outside 1..230.
    """
    sg = int(sg)
    if sg < 1 or sg > 230:
        raise ValueError(f"space-group number must be in 1..230, got {sg}")
    for upper, system in _SYSTEM_UPPER_BOUNDS:
        if sg <= upper:
            return system
    # Unreachable: 230 is the last upper bound.
    raise ValueError(f"unhandled space-group number {sg}")
