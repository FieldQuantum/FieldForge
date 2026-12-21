# AA0/AA4 strict-625 evaluation

The paper reproduction uses the same strict-625 transaction at AA0 and AA4:

- regular RL policy;
- `AAcoords` is either `0` or `4`; `AAlattice=0` in both cases;
- sampling seed `21793` and 150 rectified-flow steps;
- generate 2,500 candidates;
- pre-relax the first 650 constructible candidates with NequIP (the local stage
  is the core evaluator, `fieldforge eval -c configs/eval/strict625.yaml`);
- bind exactly 625 CIFs to the benchmark transaction;
- run 200 relaxation steps and the comprehensive MACE hull benchmark;
- require at least 80% MACE hull coverage.

For each training seed, iterations 10, 20, 30 and 40 are evaluated at AA4.
Selection maximizes the total-input rate `MSUN + SUN`; ties are resolved by
higher MSUN, higher validity and then the earlier iteration. The selected AA4
checkpoint is subsequently evaluated at AA0. Thus the RL AA0 and AA4 rows refer
to the same checkpoint and AA0 introduces no second selection step.

The unmodified SFT EMA backbone is evaluated once at AA0 and once at AA4 with
the same checkpoint, generation seed, candidate counts, relaxation, benchmark
and denominator. Together these form the four directly comparable cells:
backbone-AA0, backbone-AA4, O06-RL-AA0 and O06-RL-AA4.

SUN and MSUN are strict intersections. SUN requires stable, unique and novel;
MSUN requires metastable, unique and novel. Reported rates use 625 as the
denominator. Stable structures are not double-counted as metastable.

An evaluation is complete only when the checkpoint hash and every sampling
parameter match the recorded input signature, exactly 625 CIFs are present, the
result is parseable and finite, and MACE coverage passes the threshold.
