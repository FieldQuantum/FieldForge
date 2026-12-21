# O06 method

## Scope

O06 is a single reinforcement-learning stage initialized directly from the EMA
weights of the DNG-FF-25k quality-balanced SFT checkpoint. There is no discovery
Stage 1 and no CNOETA intermediate checkpoint in this release.

The RL rollout is stochastic. The learned flow supplies the transition mean and
endpoint-vanishing Gaussian exploration is applied independently to type,
fractional-coordinate and lattice channels with eta `0.15` on every channel.
The fractional-coordinate likelihood uses the repository's minimum-image
residual. The policy saved and evaluated after RL is the regular policy; EMA is
used only to initialize RL from the SFT checkpoint.

## O06 objective

The terminal reward combines standardized stability signals and diversity
shaping:

| Reward term | Weight |
| --- | ---: |
| stability/dense energy | 1.0 |
| metastable event | 2.0 |
| stable event | 1.0 |
| composition-valid event | 1.0 |
| AMD creativity | 1.5 |
| composition diversity | 1.0 |
| structure diversity | 0.25 |
| direct MSUN product | 0.0 |

The policy update uses group-relative standardized advantages, PPO clipping at
`0.03`, KL-to-reference coefficient `5e-4`, 25 stratified credit timesteps and
reference refresh every five iterations. The exact executable settings are in
`configs/rl/methods/stability_rl.json` and asserted against each completed
`run_config.json`.

## Checkpoint semantics

Training runs for 40 iterations and saves regular-policy checkpoints at
iterations 10, 20, 30 and 40. A full optimizer/policy/reference/RNG state is
saved every iteration for recovery. Each training seed is evaluated and selected
independently; checkpoints are never pooled across training seeds before
selection. AA4 alone selects the reported checkpoint. That exact checkpoint is
then evaluated at AA0; AA0 never participates in checkpoint selection.
