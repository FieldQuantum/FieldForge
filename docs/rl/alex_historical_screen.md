# Alex SFT50K O07 vNext6

Campaign: `alex_sft50k_o07_vnext6_20260905_r1`

All six recipes start independently from the EMA weights of the SFT50K Alex
checkpoint. They use MP20 for reward novelty and the phase diagram, minimum-image
transition density, eta 0.25, batch grouping, per-step log probability, G25
stratified credit assignment, inner epoch 1, KL 5e-4, no global anchor, and a
fixed policy reference. Training runs for 300 iterations with checkpoints at
10, 20, 30, 40, 50, 75, 100, 150, 200, 225, 250, 275, and 300.

| Recipe | LR | Standardize | Reward | Element constraint |
|---|---:|---|---|---|
| O07-FIX-L80-STD | 8e-5 | yes | O07 legacy | none |
| O07-FIX-L50-STD | 5e-5 | yes | O07 legacy | none |
| O07-FIX-L50-RAW | 5e-5 | no | O07 legacy | none |
| O07-VNEXT-PRODUCT | 5e-5 | no | Q = V M N U | none |
| O07-VNEXT-SHAPING | 5e-5 | no | 4Q + 0.5 VM + 0.5 VC | none |
| O07-VNEXT-DUAL | 5e-5 | no | 4Q + 0.5 VM + 0.5 VC | adaptive atom + presence, SFT50K-base target |

Here V is evaluator-like validity, M is soft metastability, N/U are the existing
MP20/AMD novelty and uniqueness gates, and C is bounded AMD creativity. The dual
constraint uses the saved 2,500-sample SFT50K base distribution as its explicit
screening target. Its maximum configured coefficient is 1.0; the active
coefficient is zero below Top4=0.45, ramps to 0.5 at 0.50, reaches 1.0 at 0.60,
and is calculated independently for atom and presence distributions.

Each recipe runs seeds 0-3 on GPUs 0-3. Every checkpoint receives an AA4
strict625 evaluation with seed 21793 and a raw2500 plus relaxed625 element audit.
The six launchers together produce 24 training runs and 312 strict625 results.

The launchers are idempotent: completed training and evaluation products are
reused, resumable training continues from full state, non-resumable partial
directories are archived, each training run is retried independently, and each
strict625 candidate is isolated by the common evaluation pipeline. Source and
base checkpoint identities are frozen in the campaign manifest. Re-submit the
same command after scheduler preemption or a transient failure.
