"""Check that pruning preserves all accepted assignments in Cartesian order."""
import itertools
import random

import pytest
import smact
from smact.screening import pauling_test

from fieldforge.core.metrics.crystal import _neutral_candidates


@pytest.mark.parametrize("pauling", [False, True])
def test_pruned_candidates_match_smact(pauling):
    rng = random.Random(32)
    for i in range(100):
        n = rng.randint(2, 7)
        choices = [rng.sample(range(-3, 5), rng.randint(1, 4)) for _ in range(n)]
        counts = [rng.randint(1, 4) for _ in range(n)]
        enegs = [rng.choice([1.0, 1.5, 2.0, 3.0]) for _ in range(n)]
        if i % 13 == 0:
            enegs[0] = None
        stoichs = [(c,) for c in counts]

        def accepted(states, enegs=enegs, stoichs=stoichs):
            return smact.neutral_ratios(states, stoichs=stoichs)[0] and (
                not pauling or pauling_test(states, enegs)
            )

        full = itertools.product(*choices)
        pruned = _neutral_candidates(choices, counts, enegs, pauling)
        assert list(filter(accepted, pruned)) == list(filter(accepted, full))


def test_impossible_charge_is_rejected_before_enumerating_full_product():
    choices = [[1, 2, 3, 4]] * 11
    assert not list(_neutral_candidates(choices, [1] * 11, [1.0] * 11, False))
