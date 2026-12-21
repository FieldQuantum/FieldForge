# Historical PT-to-RL representative used in the manuscript

## Evidence boundary

The manuscript's PT-to-RL row is represented by one frozen historical
two-stage trajectory. The internal experiment names were `CNOETA` for Stage 1
and `O19` for Stage 2. They are provenance labels, not paper method names. This
document records that route in detail without restoring the full historical
hyperparameter sweep to the release branch.

The exact machine-readable values are in
`configs/rl/paper/mp20_pt_rl_two_stage.json`. The 10-seed structure bundle
and its manifest are archived separately from this repository.

## Route

```text
v646 PT checkpoint, EMA weights
  -> Stage 1 discovery shaping (CNOETA), training seed 1021
  -> train 40 iterations and take it40 directly
  -> Stage 2 stability shaping (O19), training seed 0
  -> train 40 iterations
  -> AA4 strict-625 on it10/20/30/40
  -> select it20 by MSUN + SUN
  -> export a 10-seed AA4 mixture with 2,500 relaxed structures
```

Stage 1 does **not** use a small evaluation or checkpoint search in this route.
Its iteration-40 checkpoint is passed directly into Stage 2. Stage 2 candidates
are ranked by `MSUN + SUN`, then MSUN, Valid and the earlier iteration. The
selected Stage 2 checkpoint is iteration 20.

## Shared optimization and rollout settings

Both stages run for 40 iterations with batch size 96, 50 flow steps and
learning rate `8e-5`. Exploration scales are `0.20/0.20/0.20` for the type,
fractional-coordinate and lattice channels. Fractional-coordinate policy log
probabilities use the historical minimum-image residual. Advantages are
standardized over the batch with shrinkage prior 8, and selected credit steps
are stratified.

The shared reward support uses AMD creativity weight `1.5`, element-fraction
composition-diversity weight `1.0`, structure-diversity weight `0.25` and
composition-valid weight `1.0`. Reward relaxation uses a 50-step batch pass and
a 200-step deep pass for candidates below the `0.15 eV/atom` cutoff.

## Stage 1: discovery shaping

Stage 1 initializes from the EMA weights of the v646 PT checkpoint and saves a
regular RL policy. It uses two optimization epochs per rollout, KL coefficient
`5e-4`, PPO clip `0.01`, 16 stratified credit timesteps, gradient clip `1.0`
and reference refresh every 10 iterations.

The dense stability, metastable-event and stable-event weights are all zero.
The direct MSUN-product reward has weight `0.5`; composition validity is active
and gates the novelty/uniqueness contribution. The iteration-40 checkpoint has
SHA256 `b8aa08ae9c21c6255bf38efca71f0f0415c65b56a05958d931e8a08b90c231fc`.

## Stage 2: stability shaping

Stage 2 initializes from the regular Stage 1 iteration-40 policy. It uses one
on-policy optimization epoch, KL coefficient `3e-3`, PPO clip `0.03`, 25
stratified credit timesteps, gradient clip `2.0` and reference refresh every
five iterations.

Its active stability weights are dense stability `1.0`, metastable event `2.0`
and stable event `1.0`; direct MSUN-product weight is zero. The AA4 strict-625
winner is iteration 20, with checkpoint SHA256
`d26f45b687bd8f7da9578c377af185101a8d300eb892c52ca7b2ebffbdbcee95`.

## Ten-seed structure export

The selected regular policy is sampled with AAcoords `4`, AAlattice `0` and
150 RF steps. For each of ten fixed sampling seeds, 1,000 structures are
generated and 250 relaxed structures are retained. The ten equal-size subsets
are concatenated in seed order to form the 2,500-CIF manuscript bundle. The
portable manifest binds every CIF to its sampling seed, local index and SHA256.

## Reproducibility note

This is a frozen historical comparison, not the primary supported training
entry point. Exact training reproduction requires the historical source
snapshot at Git commit `9c13e216593113cffec87a072fb8ee85d408424b` and the
v646 PT checkpoint with SHA256
`b779a4a69102e59b5d3fe11eeb064054c19d5c7943959304aea47f7b9171bb02`.
The paper-facing O06 single-stage method remains the supported production route.
