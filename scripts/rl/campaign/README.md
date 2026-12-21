# Campaign runner

`run.py` executes the four O06 seed transactions in independent GPU queues.
Each GPU has a project lock and each seed has its own watchdog, status history
and required completion marker. A failed seed is recorded without corrupting
another queue.

The supported invocation is owned by `scripts/rl/mp20/reproduce.sh`.
Its preflight calls the runner with `--dry-run` to validate queue expansion
without creating candidate outputs.
