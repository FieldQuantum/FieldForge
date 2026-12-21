"""CSP evaluation utilities.

Adapted from FlowMM:
- flowmm/src/flowmm/old_eval/reconstruction_metrics.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from tqdm import tqdm


def _unpack(crystal):
    # Invalid crystals may lack a structure entirely.
    return getattr(crystal, "structure", None), bool(getattr(crystal, "valid", False))


def _match_one_target(payload):
    """Compute all k candidates of one target in a subprocess and send the result back.

    Only a module-level function (not a bound method) can be pickled into a ProcessPoolExecutor.
    Only the pymatgen Structure + valid flag are passed, not the whole Crystal object — Crystal
    also carries heavy things such as CrystalNN fingerprints, costly and pointless to pickle.
    """
    i, pred_items, gt_item, mk = payload
    matcher = StructureMatcher(**mk)
    gt_struct, gt_valid = gt_item
    out = []
    for pred_struct, pred_valid in pred_items:
        if not (pred_valid and gt_valid) or pred_struct is None or gt_struct is None:
            out.append(None)
            continue
        try:
            rms = matcher.get_rms_dist(pred_struct, gt_struct)
            out.append(None if rms is None else float(rms[0]))
        except Exception:
            out.append(None)
    return i, out


class RecEval:
    def __init__(self, pred_crys, gt_crys, stol=0.5, angle_tol=10, ltol=0.3):
        assert len(pred_crys) == len(gt_crys)
        self.matcher_kwargs = {"stol": stol, "angle_tol": angle_tol, "ltol": ltol}
        self.matcher = StructureMatcher(**self.matcher_kwargs)
        self.preds = pred_crys
        self.gts = gt_crys

    def process_one(self, pred, gt, is_valid):
        if not is_valid:
            return None
        try:
            rms_dist = self.matcher.get_rms_dist(pred.structure, gt.structure)
            if rms_dist is None:
                return None
            return rms_dist[0]
        except Exception:
            return None

    def get_match_rate_and_rms(self, pool: ProcessPoolExecutor | None = None):
        if pool is None:
            rms_dists = [
                self.process_one(pred, gt, pred.valid and gt.valid)
                for pred, gt in tqdm(zip(self.preds, self.gts), total=len(self.preds))
            ]
        else:
            tasks = (
                (i, [_unpack(pred)], _unpack(gt), self.matcher_kwargs)
                for i, (pred, gt) in enumerate(zip(self.preds, self.gts))
            )
            # map preserves target order, including failed matches (None).
            rows = pool.map(_match_one_target, tasks, chunksize=8)
            rms_dists = [row[0] for _, row in tqdm(rows, total=len(self.preds))]

        rms_dists = np.array(rms_dists)
        match_rate = sum(rms_dists != None) / len(self.preds)
        mean_rms_dist = rms_dists[rms_dists != None].mean()
        return {"match_rate": match_rate, "rms_dist": mean_rms_dist}

    def get_metrics(self):
        return self.get_match_rate_and_rms()


class RecEvalBatch(RecEval):
    def __init__(self, pred_crys, gt_crys, stol=0.5, angle_tol=10, ltol=0.3):
        if len(pred_crys) == 0:
            raise ValueError("pred_crys must contain at least one candidate list.")
        if any(len(batch) != len(gt_crys) for batch in pred_crys):
            raise ValueError("Each candidate list must match gt_crys length.")
        self.matcher_kwargs = {"stol": stol, "angle_tol": angle_tol, "ltol": ltol}
        self.matcher = StructureMatcher(**self.matcher_kwargs)
        self.preds = pred_crys
        self.gts = gt_crys
        self.batch_size = len(self.preds)
        self.all_rms_dis = None

    def _compute_all_rms(self, n_workers: int = 1) -> None:
        """Run the full batch_size × len(gts) StructureMatcher matches.

        With n_workers > 1, uses multiprocessing. **Results are bitwise identical to serial** (each
        (i,j) is independent, there is no cross-iteration state, and each writes its own cell).

        Why multiprocessing rather than multithreading: pymatgen's StructureMatcher is **pure
        Python** (lattice reduction + combinatorial search over symmetry/atom permutations), so it
        is GIL-bound and a thread pool gives zero speedup; the GPU cannot help either, this is not
        tensor math.
        At CSP@20 this is the absolute bottleneck: mp20 needs 9045×20 = 180,900 matches, measured
        at 95%+ of the total evaluation wall clock, while serial uses only 1 core.
        """
        if self.all_rms_dis is not None:
            return
        self.all_rms_dis = np.full((self.batch_size, len(self.gts)), np.nan, dtype=np.float64)

        if n_workers <= 1:
            # serial path: keeps historical behavior bitwise unchanged
            for i in tqdm(range(len(self.gts))):
                gt = self.gts[i]
                for j in range(self.batch_size):
                    pred = self.preds[j][i]
                    rmsd = self.process_one(pred, gt, pred.valid and gt.valid)
                    if rmsd is not None:
                        self.all_rms_dis[j][i] = float(rmsd)
            return

        tasks = [
            (
                i,
                [_unpack(self.preds[j][i]) for j in range(self.batch_size)],
                _unpack(self.gts[i]),
                self.matcher_kwargs,
            )
            for i in range(len(self.gts))
        ]
        workers = max(1, min(int(n_workers), len(tasks)))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, row in tqdm(
                ex.map(_match_one_target, tasks, chunksize=8), total=len(tasks)
            ):
                for j, rmsd in enumerate(row):
                    if rmsd is not None:
                        self.all_rms_dis[j][i] = float(rmsd)

    def get_match_rate_and_rms_for_k(self, k: int):
        if k <= 0 or k > self.batch_size:
            raise ValueError(f"k must be in [1, {self.batch_size}], got {k}.")
        self._compute_all_rms()
        subset = self.all_rms_dis[:k, :]
        finite_mask = np.isfinite(subset)
        has_match = finite_mask.any(axis=0)
        safe_subset = np.where(finite_mask, subset, np.inf)
        best_rms = safe_subset.min(axis=0)
        best_rms[~has_match] = np.nan
        match_rate = float(has_match.mean()) if has_match.size > 0 else 0.0
        mean_rms_dist = (
            float(best_rms[has_match].mean()) if np.any(has_match) else float("nan")
        )
        return {"match_rate": match_rate, "rms_dist": mean_rms_dist}

    def get_match_rate_and_rms(self):
        return self.get_match_rate_and_rms_for_k(self.batch_size)
