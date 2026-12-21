import os
import torch
import numpy as np
from torch.utils.data import Dataset
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from pymatgen.core.periodic_table import Element

NMAX = 20  # default max atoms for MP20; override per dataset via MP20Tokens(nmax=...)
VZ = 94  # elements are 1..94, 0 is NULL padding but there are not 94 elements in MP20!!!


def lattice_to_Y(lengths, angles_deg):
    """
    Encode lattice parameters to Y representation.
    """
    a, b, c = lengths
    alpha, beta, gamma = angles_deg
    return np.array(
        [
            np.log(a),
            np.log(b),
            np.log(c),
            np.cos(np.deg2rad(alpha)),
            np.cos(np.deg2rad(beta)),
            np.cos(np.deg2rad(gamma)),
        ],
        dtype=np.float32,
    )


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def decode_Y1(y1):
    y1 = _to_numpy(y1)
    lengths = np.exp(y1[:3])
    angles = np.degrees(np.arccos(np.clip(y1[3:], -1.0, 1.0)))
    return lengths.astype(np.float32), angles.astype(np.float32)


def tokens_to_eval_dict(item: dict, sample_idx: int = 0) -> dict:
    mask = ~_to_numpy(item["pad_mask"]).astype(bool)
    atom_types = _to_numpy(item["A0"])[mask]
    frac_coords = _to_numpy(item["F1"])[mask]
    lengths, angles = decode_Y1(item["Y1"])
    return {
        "frac_coords": frac_coords,
        "atom_types": atom_types,
        "lengths": lengths,
        "angles": angles,
        "sample_idx": sample_idx,
    }


def tokens_to_structure(item: dict):

    mask = ~_to_numpy(item["pad_mask"]).astype(bool)
    atom_types = _to_numpy(item["A0"])[mask]
    if (atom_types <= 0).any(): # invalid atomic numbers - PAD is 0
        raise ValueError("Found non-positive atomic number in unpadded positions.")
    species = [Element.from_Z(int(z)) for z in atom_types]
    frac_coords = _to_numpy(item["F1"])[mask]
    lengths, angles = decode_Y1(item["Y1"])
    lattice = Lattice.from_parameters(*(lengths.tolist() + angles.tolist()))
    return Structure(
        lattice=lattice,
        species=species,
        coords=frac_coords,
        coords_are_cartesian=False,
    )


def translate_frac_coords(frac_coords, pad_mask, rng=None):
    coords = _to_numpy(frac_coords).copy()
    mask = ~_to_numpy(pad_mask).astype(bool)
    if mask.any():
        if rng is None:
            # Use NumPy's global RNG so caller-level seeding can control augmentation.
            delta = np.random.random(3).astype(np.float32)
        else:
            try:
                delta = rng.random(3, dtype=np.float32)
            except TypeError:
                delta = np.asarray(rng.random(3), dtype=np.float32)
        coords[mask] = (coords[mask] + delta) % 1.0
    return coords


def collate_mp20_tokens(batch):
    """Simple collate function for MP20Tokens dataset."""
    out = {
        "mp_id": [b["mp_id"] for b in batch],
        "A0": torch.stack([b["A0"] for b in batch], dim=0),  # (B,NMAX)
        "F1": torch.stack([b["F1"] for b in batch], dim=0),  # (B,NMAX,3)
        "Y1": torch.stack([b["Y1"] for b in batch], dim=0),  # (B,6)
        "pad_mask": torch.stack([b["pad_mask"] for b in batch], dim=0),  # (B,NMAX)
        "num_atoms": torch.tensor([b["num_atoms"] for b in batch], dtype=torch.long),
    }
    # Crystal-system conditioning label (1..7, 0=null). Only present when the
    # dataset was built with with_crystal_system=True.
    if "cs" in batch[0]:
        out["cs"] = torch.tensor([b["cs"] for b in batch], dtype=torch.long)
    return out


class MP20Tokens(Dataset):
    """
    Plain PyTorch dataset returning dicts with:
      A0: (NMAX,) long
      F1: (NMAX,3) float
      Y1: (6,) float
      pad_mask: (NMAX,) bool   True where padded
    """

    def __init__(
        self,
        root: str,
        force_reprocess: bool = False,
        augment_translate: bool = False,
        prop_list: list[str] | None = None,
        split: str = "all",
        nmax: int = NMAX,
        mirage_infusion: bool = False,
        with_crystal_system: bool = False,
    ):
        self.root = root
        self.augment_translate = augment_translate
        self.prop_list = prop_list or []
        self.split = split
        self.nmax = int(nmax)
        if self.nmax <= 0:
            raise ValueError(f"nmax must be > 0, got {self.nmax}.")
        self.mirage_infusion = bool(mirage_infusion)
        self.with_crystal_system = bool(with_crystal_system)
        os.makedirs(root, exist_ok=True)

        split_name = "all" if split is None else split
        self.split_name = split_name
        self.cache_suffix = "" if self.nmax == NMAX else f"_nmax{self.nmax}"
        self.raw_csv = os.path.join(root, "raw", f"{split_name}.csv")
        self.proc_pt = os.path.join(
            root, "processed", f"mp20_tokens_{split_name}{self.cache_suffix}.pt"
        )
        os.makedirs(os.path.dirname(self.raw_csv), exist_ok=True)
        os.makedirs(os.path.dirname(self.proc_pt), exist_ok=True)

        if force_reprocess or (not os.path.exists(self.proc_pt)):
            self._download_if_needed()
            self._process_and_save()

        # MP20 token cache is a trusted local artifact; disable weights_only to allow full pickle.
        self.items = torch.load(self.proc_pt, weights_only=False)

        if self.with_crystal_system:
            self._attach_crystal_system_labels()

    def _attach_crystal_system_labels(self):
        """Attach a crystal-system class (1..7) to each item, keyed by mp_id.

        Reads space-group numbers from the raw CSV and maps to crystal systems.
        Keying by mp_id (not position) keeps labels correct under any filtering
        or nmax variant.
        """
        from fieldforge.core.datasets.crystal_system import load_crystal_system_labels

        mp_ids = [it["mp_id"] for it in self.items]
        labels = load_crystal_system_labels(self.raw_csv, mp_ids)
        for it, cs in zip(self.items, labels):
            it["cs"] = int(cs)

    def _download_if_needed(self):
        if os.path.exists(self.raw_csv):
            return
        from huggingface_hub import hf_hub_download

        if self.split not in ("all", None):
            raise FileNotFoundError(
                f"Missing split CSV: {self.raw_csv}. Provide raw/{self.split}.csv."
            )

        hf_hub_download(
            repo_id="chaitjo/MP20_ADiT",
            filename="raw/all.csv",
            repo_type="dataset",
            local_dir=self.root,
        )

    def _process_and_save(self):
        # Important: if you previously cached raw/all.pt with crystalnn,
        # delete it to ensure it reprocesses correctly.
        raw_cache = os.path.join(
            self.root, "raw", f"{self.split_name}_tokens{self.cache_suffix}.pt"
        )
        cached_data = None
        if os.path.exists(raw_cache):
            cached_data = torch.load(raw_cache, weights_only=False)
            if self.prop_list:
                sample = cached_data[0] if cached_data else {}
                missing_props = [k for k in self.prop_list if k not in sample]
                if missing_props:
                    cached_data = None
        if cached_data is None:
            from fieldforge.core.datasets.preprocessing_utils import preprocess

            cached_data = preprocess(
                self.raw_csv,
                niggli=True,
                primitive=False,
                graph_method="none",  # <-- key: no graphs
                prop_list=self.prop_list,
                use_space_group=False,
                # tol=0.1,
                num_workers=32,
            )
            torch.save(cached_data, raw_cache)

        items = []
        initial_total = len(cached_data)
        for d in cached_data:
            ga = d["graph_arrays"]
            atom_types = np.array(ga["atom_types"], dtype=np.int64)  # atomic numbers
            frac_coords = np.array(ga["frac_coords"], dtype=np.float32)
            lengths = np.array(ga["lengths"], dtype=np.float32)
            angles = np.array(ga["angles"], dtype=np.float32)
            n = int(ga["num_atoms"])

            # Strict filtering to match nmax.
            if n > self.nmax:
                continue
            if atom_types.max(initial=0) > VZ:
                continue

            # Build padded tensors
            A0 = np.zeros((self.nmax,), dtype=np.int64)
            A0[:n] = atom_types

            F1 = np.zeros((self.nmax, 3), dtype=np.float32)
            F1[:n] = frac_coords % 1.0

            Y1 = lattice_to_Y(lengths, angles)

            pad_mask = np.ones((self.nmax,), dtype=np.bool_)
            pad_mask[:n] = False

            items.append(
                {
                    "mp_id": d.get("mp_id", d.get("material_id", None)),
                    "A0": torch.from_numpy(A0),
                    "F1": torch.from_numpy(F1),
                    "Y1": torch.from_numpy(Y1),
                    "pad_mask": torch.from_numpy(pad_mask),
                    "num_atoms": n,
                    # keep cif for debugging/visualization:
                    # "cif": d.get("cif", None),
                }
            )
            if self.prop_list:
                for k in self.prop_list:
                    if k in d:
                        items[-1][k] = d[k]

        torch.save(items, self.proc_pt)
        self.items = items
        final_retention = len(items)

        # Write human-readable stats about filtering.
        filtered_out = initial_total - final_retention
        filtered_pct = (filtered_out / initial_total * 100.0) if initial_total else 0.0
        info_path = os.path.join(
            self.root,
            "processed",
            f"mp20_tokens_{self.split_name}{self.cache_suffix}_info.txt",
        )
        with open(info_path, "w", encoding="utf-8") as f:
            f.write(
                "MP20Tokens preprocessing summary\n"
                f"split: {self.split_name}\n"
                f"total_raw: {initial_total}\n"
                f"kept_after_filters: {final_retention}\n"
                f"filtered_out: {filtered_out}\n"
                f"filtered_pct: {filtered_pct:.2f}%\n"
                "filters:\n"
                f" - num_atoms <= NMAX ({self.nmax})\n"
                f" - max_atomic_number <= VZ ({VZ})\n"
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        if not (self.augment_translate or self.mirage_infusion):
            return item

        out = dict(item)
        if self.augment_translate:
            # translate_frac_coords returns a numpy array → from_numpy gives a
            # fresh tensor, so subsequent in-place edits won't touch the cache.
            out["F1"] = torch.from_numpy(
                translate_frac_coords(out["F1"], out["pad_mask"])
            )
        if self.mirage_infusion:
            # MiAd: replace padding-position frac coords with ~U(0,1)^3. The
            # encoder still sees A0=0 → zero type vector at these positions;
            # the train loop overwrites that zero with model.mirage_embedding.
            pad_pos = out["A0"] == 0  # (NMAX,) bool
            if pad_pos.any():
                # Defensive: if augment_translate was off, out["F1"] is still
                # the cached tensor; clone before in-place edit so the dataset
                # cache is never mutated (would corrupt across epochs / workers).
                if out["F1"].data_ptr() == item["F1"].data_ptr():
                    out["F1"] = out["F1"].clone()
                n_mirage = int(pad_pos.sum().item())
                out["F1"][pad_pos] = torch.rand(
                    (n_mirage, 3), dtype=out["F1"].dtype
                )
        return out
