"""FieldForge single command-line entrypoint.

Replaces the former combination of 18 shell scripts + 4 Python entrypoints. Subcommands
return exit codes directly -- the former `python ... | tee` pipelines took the exit code
of tee (always 0), so a Python crash was laundered into "success"; this is also the origin
of the rule in docs/DEVELOPMENT.md (Repository conventions) that "success or failure is
judged solely by whether metrics.json was written to disk".

This file deliberately adds no try/except fallback: real exceptions (missing file, config
name collision, ckpt load failure, ...) should propagate unchanged so that the process
exits with a non-zero code and prints the traceback to stderr -- that is exactly the
opposite of the problem this task fixes (the pipeline swallowing exit codes); a fallback
that swallows exceptions would repeat the same mistake.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import warnings
import zlib
from pathlib import Path

from fieldforge.core._config import (
    _flatten,
    apply_overrides,
    config_to_args,
    derive_report_dir,
    load_config,
    validate_args,
)


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fieldforge")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in [
        ("train", "Train a DNG or CSP model"),
        ("eval", "Evaluate a checkpoint"),
        ("sample", "Offline sampling without running the evaluation stack"),
        ("resolve", "Expand and print the config without running any training/evaluation"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("-c", "--config", required=(name != "resolve"))
        if name == "resolve":
            p.add_argument("config_pos", nargs="?")
            # Final review I2: --check lets resolve double as a strict "validate only, no
            # training" channel (see the docstring of _run_resolve_check). The dest of
            # --command is deliberately not named "command" -- the sub.add_parser line
            # already stores the subcommand name (always "resolve" here) on ns.command;
            # if the default dest (the identically named "command" derived from
            # "--command") were used here too, parse_args would overwrite ns.command with
            # "train"/"eval"/"sample", and the `ns.command == "resolve"` branch at the top
            # of main() would be corrupted.
            p.add_argument(
                "--check", action="store_true",
                help=(
                    "Only validate the config (flag recognition/type/choices via "
                    "config_to_args, plus the validate_args semantic checks for train) "
                    "without printing the expanded JSON or entering any train/eval/sample "
                    "main(). On success print a one-line confirmation and exit 0; "
                    "unrecognized keys, flag type/choices errors and validate_args errors "
                    "all print a clear error and exit non-zero. Must be combined with "
                    "--command to select which subcommand's parser to validate against."
                ),
            )
            p.add_argument(
                "--command", dest="check_command", choices=["train", "eval", "sample"],
                default=None,
                help=(
                    "For --check only, and required: which subcommand this config is meant "
                    "to be fed to -- train/eval/sample each have their own, mutually "
                    "incompatible parser (Global Constraint 11), which cannot be inferred "
                    "reliably from the config content alone (by convention sample reuses "
                    "eval's config file directly with identical content; see the sample "
                    "invocation example in README section 2, Evaluation)."
                ),
            )
        p.add_argument("--set", dest="overrides", action="append", default=[],
                       metavar="KEY=VALUE", help="Override config entries, e.g. --set optim.lr=1e-5")
        if name in ("eval", "sample"):
            p.add_argument("--ckpt")
            # Task 18: download a pretrained ckpt from the HF Hub (cached), see
            # fieldforge.core.calculate.pretrained.resolve_pretrained. When given together
            # with --ckpt, --ckpt takes precedence (see the assignment order in main()).
            p.add_argument(
                "--model",
                help=(
                    "Model alias or relative .pt path in FieldQuantum/FieldForge on "
                    "Hugging Face. Only load trusted checkpoints. --ckpt takes precedence."
                ),
            )

    p_table = sub.add_parser(
        "table", help="Aggregate the metrics.json files under report directories into a table"
    )
    p_table.add_argument("paths", nargs="+")
    p_table.add_argument("--format", default="plain", choices=["plain", "markdown", "csv"])

    p_dl = sub.add_parser("download", help="Download datasets")
    # nargs="+" (rather than the brief's original single-string default="all"): aligns
    # semantically with the --datasets of datasets/download.py itself (also nargs="+"),
    # allowing `fieldforge download --datasets mp20 mpts_52` to forward several dataset
    # names at once.
    p_dl.add_argument("--datasets", nargs="+", default=["all"])

    return parser


def _resolved_config(ns: argparse.Namespace) -> dict:
    path = ns.config or getattr(ns, "config_pos", None)
    if path is None:
        raise SystemExit("resolve requires a config path")
    return apply_overrides(load_config(path), ns.overrides)


def _parser_for(command: str, args_csp: bool = False) -> argparse.ArgumentParser:
    """4 independent parsers, selected by subcommand (Global Constraint 11).

    train and sample each have exactly one parser, independent of args_csp (CSP/DNG
    branch inside the same entrypoint on --csp or on the ckpt contents). eval has two
    parsers (eval_dng / eval_csp) that are mutually incompatible -- e.g. only eval_csp
    has --split/--topk_list/--match_workers, and only eval_dng has --report_dir rather
    than --output_dir (Global Constraint 10); picking the wrong parser does not raise, it
    silently warn-and-skips the keys unique to the other one and produces an evaluation
    that looks successful but is actually mismatched, so args_csp must come from the
    config contents and cannot be omitted.
    """
    if command == "train":
        from fieldforge.core._config import build_parser
        return build_parser()
    if command == "sample":
        from fieldforge.core.components.sample import build_parser
        return build_parser()
    # Apart from train/sample, callers should currently only pass "eval" (resolve/table/
    # download each return early in main() and never reach here) -- assert explicitly
    # rather than silently falling through to the eval branch, turning the implicit
    # contract ("any unknown string is treated as eval") into a loud failure, so that a
    # future subcommand added without a branch here is not quietly mishandled as eval.
    assert command == "eval", f"unexpected command: {command}"
    module = "eval_csp" if args_csp else "eval_dng"
    mod = __import__(f"fieldforge.core.components.{module}", fromlist=["build_parser"])
    return mod.build_parser()


def _torchrun_executable() -> str:
    """Prefer the ``torchrun`` next to the current interpreter (the sibling script inside the venv).

    ``os.execvp`` only looks up executable names on ``PATH``; this repository's convention
    is to not activate the venv and call ``.venv/bin/python`` directly (see README section
    "Environment setup"), so ``.venv/bin`` is usually not on ``PATH`` and passing the bare
    string ``"torchrun"`` raises ``FileNotFoundError``. The sibling in the directory of
    ``sys.executable`` is more robust: however `fieldforge`/`python -m` is invoked, the
    torchrun installed next to it is there. If it is not found, fall back to the PATH
    lookup (e.g. a future scenario of a regular packaged install with the venv activated).
    """
    candidate = Path(sys.executable).with_name("torchrun")
    return str(candidate) if candidate.is_file() else "torchrun"


def _maybe_exec_torchrun(cfg: dict, argv: list[str]) -> None:
    """Re-launch ourselves under torchrun on multi-GPU. Return at once if already inside torchrun.

    Replaces the hand-assembled ``torchrun --nproc_per_node=N --master_port=P`` in the 18
    scripts. ``master_port`` is derived from a hash of ``run_name`` so that different runs
    naturally spread over different ports and nobody has to pick an unused port by hand --
    using ``zlib.crc32`` rather than the built-in ``hash()``: the latter depends on
    ``PYTHONHASHSEED``, so the same run would get a different port on every launch. An
    explicit ``launcher.master_port`` takes precedence (the numerical comparison of this
    task pinned the port this way to avoid port conflicts on a shared multi-user machine).
    """
    launcher = cfg.get("launcher") or {}
    nproc = int(launcher.get("nproc_per_node", 1))
    if nproc <= 1 or "RANK" in os.environ:
        return
    run_name = str(cfg.get("run_name", "fieldforge"))
    port = int(launcher.get("master_port") or 29500 + zlib.crc32(run_name.encode()) % 400)
    torchrun = _torchrun_executable()
    cmd = [
        torchrun, f"--nproc_per_node={nproc}", f"--master_port={port}",
        "-m", "fieldforge.core._cli", *argv,
    ]
    os.execvp(torchrun, cmd)


def _require_eval_ckpt_source(ns: argparse.Namespace, cfg: dict) -> None:
    """The eval subcommand needs at least one **actually wired** ckpt source (Task 13 review M5).

    None of the eval configs sets train_output_dir explicitly; without a source, the run
    would fall through to the default ``outputs/train_{dng,csp}/<main-line run name>`` in
    the eval_dng.py / eval_csp.py parsers -- that is the output directory of the training
    recipe shipped with the repository, which only exists if that recipe was actually run
    on this machine. Letting "which ckpt to evaluate" implicitly depend on a directory that
    may not exist and is not necessarily what the user intended is a bad smell, so a
    readable error is raised here before dispatch.

    ``--model`` (HF Hub pretrained name) **counts** as a source (Task 18, reversing the
    judgement of Task 15 review I1): in main(), after ``config_to_args``, when ``--model``
    is given and there is no earlier ``--ckpt``, it calls
    ``fieldforge.core.calculate.pretrained.resolve_pretrained`` to actually download (or
    hit the cache) and assigns the result to ``args.checkpoint`` -- it is a second input
    form of the same thing as ``--ckpt``, no longer the empty shell of Task 15 review time
    where "the parser declared the flag but no downstream code in the whole repository
    read ns.model". Back then it was excluded to prevent `--model foo` (without --ckpt /
    train_output_dir) from being silently let through and quietly falling back to the
    legacy default train_output_dir of the downstream eval_dng / eval_csp parser -- if
    that directory happened to still hold an old ckpt with a realistic-looking version
    name, the user would evaluate a completely unrelated model without any notice. Now
    --model really resolves to a ckpt path (or fails inside resolve_pretrained because the
    name does not exist / the repository on the HF Hub is not ready), so there is no more
    silent fallback of the "looks like a source was given but actually nothing was" kind,
    and letting it through is safe.
    """
    has_source = (
        bool(getattr(ns, "ckpt", None))
        or bool(getattr(ns, "model", None))
        or bool(_flatten(cfg).get("train_output_dir"))
    )
    if not has_source:
        raise SystemExit(
            "fieldforge eval requires at least one ckpt source: one of --ckpt <path>, "
            "--model <name> (downloads pretrained weights from the HF Hub), or "
            "train_output_dir in the config. With none given it would fall through to the "
            "legacy default of the evaluation entrypoint parser, a path that no longer exists."
        )


def _resolve_auto_resume(cfg: dict, output_dir: str) -> str | None:
    """Resolve the top-level config field ``resume`` into the final ``--resume`` value fed to train.

    Follows the auto-resume convention of the historical training scripts (`resume` shares
    the same key name as the training parser's --resume, reused as a tri-state):
      - absent / 'auto' (case-insensitive) -- use resolve_resume to find the newest
        step_*.pt under output_dir automatically (default behavior: if a ckpt exists,
        resume training from it directly).
      - 'none' -- do not resume; start from scratch.
      - any other string -- used directly as an explicit ckpt path, no automatic scan.

    The caller must **unconditionally** overwrite args.resume with the return value (not
    only when it is truthy) -- otherwise the literal string 'none' would leak straight from
    config_to_args into args.resume, and train.py would treat it as a path and blow up on
    torch.load('none').
    """
    # Local import: pulls in torch, about 50 seconds. resolve/table/download should not
    # pay that cost.
    from fieldforge.core.common.checkpoint import resolve_resume
    raw = _flatten(cfg).get("resume")
    mode = "auto" if raw is None else str(raw).strip().lower()
    if mode in ("auto", "none"):
        found = resolve_resume(Path(output_dir), mode=mode)
        return str(found) if found is not None else None
    return str(raw)


def _fill_default_report_dir(cfg: dict, args: argparse.Namespace, is_csp: bool) -> None:
    """Derive the report directory via derive_report_dir when the config does not give one
    explicitly (following the directory naming of the historical evaluation scripts). Pick
    the right flag name per subcommand: DNG evaluation fills report_dir, CSP evaluation
    fills output_dir (Global Constraint 10 -- eval_dng has no --output_dir and eval_csp
    has no --report_dir; setattr with the wrong name merely adds a stray attribute the
    parser does not know about, which neither raises nor takes effect, so the choice must
    be exact based on is_csp).
    """
    flag = "output_dir" if is_csp else "report_dir"
    if _flatten(cfg).get(flag):
        return  # given explicitly in the config; respect the user's choice
    if not getattr(args, flag, ""):
        setattr(args, flag, derive_report_dir(cfg))


def _warn_if_seed_split_drops_remainder(base_args: argparse.Namespace, n: int) -> None:
    """Print a warning when total % n != 0 (Task 15 review, "review focus 5").

    The integer division itself is not a new regression -- the original bash
    (``$(( NUM_SAMPLES / N_ALL_SEEDS ))``) truncated too, and the 10-seed main line
    (10000/2500 are both divisible by 10) is unaffected. But the commit message claimed
    the protocol invariant is "now guaranteed by the CLI's division" -- for an N that does
    not divide evenly, the division merely drops the remainder silently and does not
    really "guarantee" anything. This does not block the run (a non-divisible total still
    proceeds with floor(total/n), behavior unchanged); it only turns "shares do not add up
    to the total" from unobservable into a stderr warning, instead of pretending the
    protocol invariant holds.
    """
    for attr in ("num_samples", "thermo_count"):
        if not hasattr(base_args, attr):
            continue
        total = int(getattr(base_args, attr))
        remainder = total % n
        if remainder:
            per_seed = total // n
            print(
                f"[warn] {attr}={total} is not divisible by the seed count {n}: per-seed share "
                f"floor({total}/{n})={per_seed}, {n} shares total {per_seed * n}, which is "
                f"{remainder} less than the total (integer division truncates silently -- the "
                "protocol invariant does not hold for this N; not a new regression, it is just "
                "printed now).",
                file=sys.stderr,
            )


def _run_eval_seeds(module, base_args: argparse.Namespace, seeds: list, **kwargs) -> int:
    """The N-seed loop of LeMat-Bench.

    num_samples / thermo_count in the config are specified as **totals**; here they are
    divided by the seed count to get the per-seed share (integer division, matching the
    bash arithmetic `$(( NUM_SAMPLES / N_ALL_SEEDS ))` of the original script), and
    module.main() is called once per seed with run_name fixed to ``seed_<S>`` (same as the
    original script; no configurable prefix). When the total is not divisible by the seed
    count, ``_warn_if_seed_split_drops_remainder`` prints a stderr warning (Task 15 review,
    "review focus 5") -- it does not block the run, it just no longer swallows the
    remainder silently.

    Exceptions are not swallowed: an exception raised inside one seed propagates upward
    directly and aborts the whole loop -- this is the consistent "fail loudly" philosophy
    of _cli.py, not the silent continuation of the historical bash version ("pipeline
    always 0, judge success by metrics.json"). But when a seed cleanly returns a non-zero
    code, the historical behavior is kept: the remaining seeds still run to completion
    (rather than aborting early), and the **first** non-zero code is returned in the end
    (Task 15 review M1: the previous implementation used `if seed_rc != 0: rc = seed_rc`,
    overwriting every time, so it actually returned the last non-zero code, contradicting
    the "first" this docstring has always claimed -- the `and rc == 0` condition locks rc
    once it has been hit by the first non-zero value).
    """
    n = len(seeds)
    if n <= 0:
        raise ValueError("seeds list must not be empty")
    _warn_if_seed_split_drops_remainder(base_args, n)
    rc = 0
    for seed in seeds:
        seed_args = copy.deepcopy(base_args)
        seed_args.sample_seed = int(seed)
        seed_args.run_name = f"seed_{seed}"
        if hasattr(seed_args, "num_samples"):
            seed_args.num_samples = int(seed_args.num_samples) // n
        if hasattr(seed_args, "thermo_count"):
            seed_args.thermo_count = int(seed_args.thermo_count) // n
        print(f"[lematbench] seed={seed} ({n} seeds, run_name={seed_args.run_name})")
        seed_rc = module.main(seed_args, **kwargs) or 0
        if seed_rc != 0 and rc == 0:
            rc = seed_rc
    return rc


_RESOLVE_CHECK_WARNING_MARKER = "not recognized by this parser"


def _run_resolve_check(cfg: dict, command: str | None) -> int:
    """Implementation of ``fieldforge resolve --check`` (final review I2).

    Runs only as far as "is the config valid for this subcommand's parser" --
    config_to_args (flag recognition + argparse's own type/choices conversion) plus, only
    when command == "train", the cross-field semantic validation of validate_args -- and
    then returns directly: it does not print the expanded config, does not import any
    train/eval/sample main(), and certainly does not actually run training/evaluation
    (that is a GLOBAL CONSTRAINT; this function touches no line of
    train_main/eval_*_main/sample_main).

    Why validate_args is only called when command == "train": the whole repository has a
    single implementation of validate_args (fieldforge.core._config.validate_args,
    imported at the top of this file), and it is only ever called from
    components/train.py -- the fields it reads (args.csp/args.d_model/args.n_heads/
    args.use_mirage_infusion/...) are exclusive to the training parser; the Namespaces of
    eval_dng/eval_csp/sample simply do not have these attributes, and forcing the call
    would raise AttributeError on the spot. eval/sample currently have no deeper semantic
    validation layer beyond argparse's own type/choices -- config_to_args is already all
    the static validation these two paths can do; this reflects the status quo faithfully
    and is not the kind of new validation this task was meant to add.

    Why an explicit --command is required and cannot be inferred from the config
    content/path: per the canonical usage recorded in README section 2 (Evaluation),
    sample reuses eval's config file directly (e.g.
    `fieldforge sample -c configs/eval/dng.yaml --ckpt <ckpt> --set
    output_dir=<dir>`) -- the same yaml goes to two incompatible parsers for eval and
    sample with identical content, so the config alone cannot reliably tell them apart;
    inferring from the directory path (e.g. "everything under configs/eval/ is eval")
    would more or less work for the 7 configs shipped with the repository, but for configs
    the user stores elsewhere (temporary files under tests/, future directory layouts) it
    would silently guess wrong without raising -- more dangerous than requiring an
    explicit argument. Hence the choice here is "require explicit": without --command,
    fail and exit immediately, rather than using a heuristic that is right most of the
    time, wrong some of the time, and silent when wrong.

    Unrecognized keys on the default path (config_to_args itself, which the real
    train/eval/sample dispatch in main() goes through) only warn and do not count as a
    failure -- the Global Constraint explicitly requires that the default-path warn must
    not be escalated to an error (it would break the 7 existing configs that rely on the
    whitelist mechanism). The approach here is to convert, only inside the newly added
    strict --check channel, the fact that "config_to_args observed an unrecognized key"
    (intercepted via warnings.catch_warnings(record=True), without modifying the behavior
    of config_to_args itself) into this function's own failure return -- for every other
    caller of config_to_args (the default path of main(), existing tests) the behavior is
    entirely unchanged: still just warnings.warn.
    """
    if command is None:
        print(
            "fieldforge resolve --check requires an explicit --command {train,eval,sample} "
            "-- by convention sample reuses eval's config file directly (the two can be "
            "byte-identical), so which parser to validate against cannot be inferred "
            "reliably from this config's content or path alone.",
            file=sys.stderr,
        )
        return 2

    is_csp = bool(_flatten(cfg).get("csp", False)) if command == "eval" else False
    parser = _parser_for(command, is_csp)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            args = config_to_args(cfg, parser)
        except SystemExit as exc:
            print(
                f"[check] FAILED: config is invalid for the `{command}` parser -- a flag type "
                "or choices value is illegal (see the argparse error printed above).",
                file=sys.stderr,
            )
            return exc.code or 2

    unrecognized = [
        w for w in caught
        if issubclass(w.category, UserWarning) and _RESOLVE_CHECK_WARNING_MARKER in str(w.message)
    ]
    if unrecognized:
        for w in unrecognized:
            print(f"[check] {w.message}", file=sys.stderr)
        print(
            f"[check] FAILED: config contains keys the `{command}` parser does not recognize "
            "(see above; usually a typo, or the key is only valid for another subcommand). "
            "On the default path, `fieldforge train/eval/sample` still only warns and keeps "
            "running in the same situation -- --check is a new strict channel that does not "
            "change the default behavior.",
            file=sys.stderr,
        )
        return 2

    if command == "train":
        try:
            validate_args(args, parser)
        except SystemExit as exc:
            print(
                "[check] FAILED: validate_args rejected this config's field combination "
                "(see the error above).",
                file=sys.stderr,
            )
            return exc.code or 2

    label = command + (" (csp)" if is_csp else "")
    validated = "config_to_args" + ("+validate_args" if command == "train" else "")
    print(f"[check] OK: config is valid for `{label}` ({validated} all passed, unrecognized keys: 0).")
    return 0


def main(argv: list[str] | None = None) -> int:
    ns = build_cli_parser().parse_args(argv)

    if ns.command == "resolve":
        cfg = _resolved_config(ns)
        if ns.check:
            return _run_resolve_check(cfg, ns.check_command)
        # Print the **nested** structure (the shape the user sees when editing the yaml),
        # not the flattened flags -- flattening is only an internal step before feeding a
        # specific parser; the purpose of resolve is human inspection.
        print(json.dumps(cfg, indent=2, ensure_ascii=False, default=str))
        return 0

    if ns.command == "table":
        from fieldforge.core.components.table import main as table_main
        return table_main([*ns.paths, "--format", ns.format]) or 0

    if ns.command == "download":
        from fieldforge.core.datasets.download import main as dl_main
        return dl_main(["--datasets", *ns.datasets]) or 0

    # Shared path for train / eval / sample: expand the config -> determine csp -> pick
    # the right parser -> flatten into argv and hand it to that parser. is_csp is read
    # once and the same value is reused by both the train and the eval dispatch (rather
    # than getattr("csp", False) on args as in an early draft -- neither the eval_dng nor
    # the eval_csp parser registers --csp, so that read is always False and would
    # misroute CSP evaluation to eval_dng).
    #
    # The "same-named key across groups" exception that _flatten may raise is deliberately
    # not caught here: even if it were, config_to_args would _flatten the same cfg again
    # internally and the same exception would surface on the next line anyway -- catching
    # it only moves the crash a few lines later and buys no "graceful degradation"; better
    # to let it propagate unchanged at the first opportunity.
    cfg = _resolved_config(ns)

    if ns.command == "train":
        # On multi-GPU this os.execvp replaces the whole current process, so the code
        # below never runs in this process; when already inside torchrun (RANK is set) or
        # on a single GPU it returns unchanged.
        _maybe_exec_torchrun(cfg, argv if argv is not None else sys.argv[1:])

    if ns.command == "eval":
        _require_eval_ckpt_source(ns, cfg)

    is_csp = bool(_flatten(cfg).get("csp", False))
    parser = _parser_for(ns.command, is_csp)
    args = config_to_args(cfg, parser)
    # --ckpt takes precedence over --model (Task 18): both are just two input forms of
    # "set args.checkpoint to a concrete path" -- --ckpt already is a path and is used as
    # is; --model must first go through resolve_pretrained to download from the HF Hub
    # (or hit the local cache) before a path can be resolved, and is only triggered when
    # there is no more explicit --ckpt, avoiding an unnecessary cache lookup when the user
    # has already given an exact path. Only meaningful for eval/sample (only those two
    # subcommands' parsers register --ckpt/--model; train's ns has neither attribute, so
    # getattr falls to the default None and nothing is triggered by mistake). Lazy import:
    # paths that do not involve ckpt download (train/resolve/table/download etc.) need not
    # pay an extra import for the unused --model branch.
    if getattr(ns, "ckpt", None):
        args.checkpoint = ns.ckpt
    elif getattr(ns, "model", None):
        from fieldforge.core.calculate.pretrained import resolve_pretrained
        args.checkpoint = str(resolve_pretrained(ns.model))

    if ns.command == "train":
        # Unconditional overwrite: all resume states (absent/auto/none/explicit path) must
        # have their final value decided through this path; do not assign only when truthy
        # (see the docstring of _resolve_auto_resume).
        args.resume = _resolve_auto_resume(cfg, args.output_dir)
        if args.resume:
            print(f"[resume] auto-resume from {args.resume}")
            if getattr(args, "init_from", None):
                # The SFT run already has its own step_*.pt (re-run after an interruption):
                # resume from its own checkpoints instead of warm-starting from the donor
                # again -- otherwise every re-run would restart from step 0, and
                # validate_args would reject resume/init_from appearing together.
                print(
                    f"[init_from] ignored: {args.output_dir} already has its own "
                    f"checkpoints, resuming them instead of warm-starting from {args.init_from}"
                )
                args.init_from = None
        elif getattr(args, "init_from", None):
            print(f"[init_from] warm-start from {args.init_from} (fresh optimizer, step 0)")
        from fieldforge.core.components.train import main as train_main
        return train_main(args) or 0
    if ns.command == "sample":
        from fieldforge.core.components.sample import main as sample_main
        return sample_main(args) or 0

    # ns.command == "eval": the report_dir vs output_dir inconsistency (Global
    # Constraint 10) needs no special handling when picking the parser -- the parser was
    # already chosen correctly by is_csp above, that parser registers the correct flag
    # name itself, and config_to_args accepts it as given; to change the output directory
    # use --set report_dir=... for DNG and --set output_dir=... for CSP.
    # _fill_default_report_dir selects the same flag name by is_csp again internally; the
    # two decisions must agree (both based on the same is_csp).
    entry = "eval_csp" if is_csp else "eval_dng"
    module = __import__(f"fieldforge.core.components.{entry}", fromlist=["main"])
    _fill_default_report_dir(cfg, args, is_csp)

    # seeds: a list (e.g. configs/eval/lematbench.yaml) -- num_samples/thermo_count in the
    # config are totals; _run_eval_seeds divides them into per-seed shares and runs each.
    seeds = _flatten(cfg).get("seeds")
    if seeds:
        if not is_csp:
            return _run_eval_seeds(module, args, seeds, resources=module.EvaluationResources())
        return _run_eval_seeds(module, args, seeds)
    return module.main(args) or 0


if __name__ == "__main__":
    sys.exit(main())
