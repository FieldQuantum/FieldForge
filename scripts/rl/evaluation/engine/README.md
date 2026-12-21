# Exact-625 evaluation engine

This directory contains only the shell and Python components required by the
O06 AA4 strict-625 transaction:

1. generate 2,500 structures from a bound checkpoint and pre-relax the first
   650 constructible ones with NequIP — both by `fieldforge eval` (the core
   evaluator) with `configs/eval/strict625.yaml`;
2. keep every successfully relaxed structure as a CIF;
3. select exactly 625 CIFs;
4. evaluate SUN, MSUN and stability with MACE/LeMat-GenBench;
5. validate cardinality, coverage, hashes and cache signatures.

All scientific assets and cache locations are supplied through environment
variables. The engine contains no user-specific absolute paths.
