# Strict evaluation tools

`strict625.py` is the paper-facing evaluation entrypoint. It delegates structure
generation and NequIP pre-relaxation (`fieldforge eval` with
`configs/eval/strict625.yaml`), exact-CIF selection and MACE/LeMat-GenBench
evaluation to the versioned `engine/` scripts, then validates the complete
transaction.

```bash
python scripts/rl/evaluation/strict625.py \
  --manifest candidates.tsv --gpus 0 --sample-seed 21793 \
  --aa-coords 4 --aa-lattice 0 --rf-steps 150 --dry-run
```

Production use is orchestrated by `scripts/rl/mp20/reproduce.sh` so
that checkpoint hashes, seed isolation and completion markers are enforced.
