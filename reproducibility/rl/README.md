# RL reproducibility evidence

This directory holds the reference result that the RL launchers read; it is
not executable source code. The shared implementation lives in
`src/fieldforge/rl`, configurations in `configs/rl`, and launchers in
`scripts/rl`.

```text
reproducibility/rl/
├── results/
│   └── mp20/stability_rl_aa4_strict625.json   # four-seed strict-625 summary read by scripts/rl/mp20/reproduce.sh
└── README.md
```

The frozen structure bundles (10-seed × 250 relaxed CIFs), per-run manifests
and LeMat-GenBench result files are not shipped with the repository.
Checkpoints, datasets, interatomic potentials, phase diagrams and benchmark
caches remain external inputs; the launchers bind them by path and SHA256.
New runs must write to `artifacts/` or another user-selected output directory,
never into this tree.

Internal labels such as `O06`, `C015` and `DNG-O07` are retained only as
provenance aliases. They are not public method names.
