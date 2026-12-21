# Alex RL provenance

The original experiments included uncommitted changes. Use the checkpoint
hashes below and the portable recipes in `configs/rl/paper` to identify the
runs extracted on 2026-09-22.

## External checkpoints

| Route | Checkpoint identity | SHA256 |
| --- | --- | --- |
| PT→RL base | v646 RoPE Alex `step_2100000.pt`, regular | `ed0ab3d896779b6da48daeea1a3393fd4c38e2e654e05442de7db1c8c3d95218` |
| PT→SFT→RL base | Alex SFT `step_0050000.pt`, EMA initialization | `d97dfbb9177b40cfde96dde05c3b52255f9beac8130db34de34da210d8c173d8` |
| PT→SFT→RL paper checkpoint | `DNG-O07 s2 it150`, regular evaluation | `109e8284e563ce27938d3ed47a17f6068437125729175f3be1f27bd4cd77653f` |

The checkpoints, original run manifests and evaluation bundles are external
artifacts. The PT→RL evaluation used 625 structures. The PT→SFT→RL evaluation
used 2,500 relaxed CIFs across ten seeds.
