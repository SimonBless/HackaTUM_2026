"""Fit and store one alignment from a YAML config (PRD section 7).

    PY=~/miniconda3/envs/hk-align/bin/python
    $PY -I pipeline/alignment/scripts/align.py CONFIG --dry-run          # name, sizes, memory, what exists
    $PY -I pipeline/alignment/scripts/align.py CONFIG                    # every seed of the config, here
    $PY -I pipeline/alignment/scripts/align.py CONFIG --seed 734796314   # one seed
    $PY -I pipeline/alignment/scripts/align.py CONFIG --submit           # one Slurm array task per unfinished seed

A finished seed is skipped only if it was fitted from the same inputs (same sources, layers, row counts and store
meta.json); a folder fitted from anything else is an error unless --overwrite.
Output: $HK_ALIGNMENTS/<name>/seed_<seed>/ (default ~/alignments). Run record:
pipeline/alignment/runs/<date>_<name>/ (config.yaml, run.json, seeds/seed_<seed>.jsonl with one event per line).
"""

from __future__ import annotations

import argparse
import datetime as dt
import multiprocessing
import os
import shlex
import signal
import subprocess
import sys
import traceback
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parents[1]
if str(STAGE_DIR) not in sys.path:  # `python -I` does not add any script folder to sys.path
    sys.path.insert(0, str(STAGE_DIR))

from alignment_pipeline.config import (  # noqa: E402
    effective_num_clusters, fingerprint, load_config, name_of, qap_seconds_estimate,
)
from alignment_pipeline.output import (  # noqa: E402
    PROJECTION_FILE,
    REPO_DIR,
    ExistingAlignmentMismatch,
    ProjectionMismatch,
    append_seed_status,
    build_info,
    build_projection,
    check_existing,
    check_projection,
    git_state,
    now_utc,
    recover_stale,
    run_dir_for,
    shapes_of_seed,
    side_summary,
    slurm_ids,
    write_alignment,
    write_projection,
    write_run_record,
)
from alignment_pipeline.transform import alignments_root, seed_dir_name  # noqa: E402

SBATCH_SCRIPT = STAGE_DIR / "scripts" / "align.sbatch"
DEFAULT_RUNS_DIR = STAGE_DIR / "runs"


class Terminated(BaseException):
    """SIGTERM (scancel, Slurm time limit or preemption). A BaseException, so no ``except Exception`` swallows it;
    ``main`` records every unfinished seed as failed and exits with 143."""


def _on_sigterm(signum, frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a second SIGTERM must not interrupt the recording
    for child in multiprocessing.active_children():  # spawned restart workers (--workers > 1) do not get the
        child.terminate()                              # signal when only this process is killed
    raise Terminated(f"terminated by signal {signum}")


class Progress:
    """What ``main`` needs to record a termination: where, which seeds, and which already have a final event."""

    def __init__(self):
        self.run_dir = None
        self.base = {}
        self.seeds = []
        self.closed = set()

    def record(self, seed: int, event: dict) -> None:
        append_seed_status(self.run_dir, seed, event)
        if event["status"] != "running":
            self.closed.add(seed)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    which = p.add_mutually_exclusive_group()
    which.add_argument("--seed", type=int, help="fit only this seed (must be one of the config's seeds)")
    which.add_argument("--seed-index", type=int, help="fit only the i-th seed of the config (Slurm array index)")
    p.add_argument("--overwrite", action="store_true", help="refit seeds that already have a finished folder")
    p.add_argument("--dry-run", action="store_true", help="resolve and print; write nothing")
    p.add_argument("--workers", type=int, default=1, help="processes for the initialization restarts (result is "
                   "the same for any value; each uses 4 torch threads and its own copy of the data)")
    p.add_argument("--run-date", default=None, help="date of the run record folder, YYYY-MM-DD (default: today)")
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="run record root (default: the stage's runs/)")
    p.add_argument("--verbose", action="store_true", help="progress bars of the aligner")
    sub = p.add_argument_group("Slurm (--submit)")
    sub.add_argument("--submit", action="store_true", help="submit one array task per unfinished seed")
    sub.add_argument("--partition", default="NORMAL")
    sub.add_argument("--time", default="01:00:00")
    sub.add_argument("--cpus", type=int, default=None, help="CPUs per task (default: 4 per worker)")
    sub.add_argument("--mem", default="32G")
    sub.add_argument("--python", default=sys.executable, help="python of the job (default: this one)")
    sub.add_argument("--test-only", action="store_true", help="pass --test-only to sbatch (validates, submits nothing)")
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("--workers must be >= 1")
    if args.cpus is None:
        args.cpus = 4 * args.workers  # upstream fits on 4 torch threads per process (unpaired_rosetta.determinism)
    if args.run_date is None:
        args.run_date = dt.date.today().isoformat()
    else:
        try:
            dt.date.fromisoformat(args.run_date)
        except ValueError:
            p.error(f"--run-date must be YYYY-MM-DD, got {args.run_date!r}")
    return args


def selected_seeds(config, args) -> list[int]:
    if args.seed is not None:
        if args.seed not in config.seeds:
            raise SystemExit(f"--seed {args.seed} is not one of the config's seeds {list(config.seeds)}")
        return [args.seed]
    if args.seed_index is not None:
        if not 0 <= args.seed_index < len(config.seeds):
            raise SystemExit(f"--seed-index {args.seed_index} is out of range for {len(config.seeds)} seeds")
        return [config.seeds[args.seed_index]]
    return list(config.seeds)


def seed_state(seed_dir: Path, fp: dict) -> tuple[str, str | None]:
    """("absent", None), ("finished", None) or ("mismatch", reason): the same check for run, dry run and submit."""
    if not seed_dir.is_dir():
        return "absent", None
    try:
        check_existing(seed_dir, fp)
    except ExistingAlignmentMismatch as error:
        return "mismatch", str(error)
    return "finished", None


def projection_state(alignment_dir: Path, config, resolved_a, resolved_b) -> tuple[str, str | None]:
    """("absent" | "current" | "stale", None) or ("mismatch", reason) for the alignment's projection.json."""
    try:
        return check_projection(alignment_dir, fingerprint(config, resolved_a, resolved_b, 0)), None
    except ProjectionMismatch as error:
        return "mismatch", str(error)


PROJECTION_LABELS = {
    "absent": "missing (written with the first finished seed; for finished seeds, by a run without --submit)",
    "current": "current",
    "stale": "stale (rewritten by the next run)",
}


def memory_estimate_gb(resolved_a, resolved_b, params, workers: int = 1) -> float:
    """Rough peak: X, Y, the projected and centred copies, the read-out queries, the b x b assignments, and one
    copy of both centred sets per spawned restart worker."""
    n, d_a = sum(r.n_rows for r in resolved_a), resolved_a[0].dim
    m, d_b = sum(r.n_rows for r in resolved_b), resolved_b[0].dim
    d_mapped = min(d_a, d_b)
    b = min(params["batch_size"], max(n, m))
    floats = n * d_a + 2 * n * d_mapped + n * d_b + 2 * m * d_b
    if workers > 1:
        floats += workers * (n * d_mapped + m * d_b)
    return (4 * floats + 3 * 8 * b * b) / 1e9


def print_plan(name, alignment_dir, resolved_a, resolved_b, config, seeds, workers) -> None:
    print(f"name    {name}")
    print(f"output  {alignment_dir}")
    for side, resolved in (("A", resolved_a), ("B", resolved_b)):
        total = sum(r.n_rows for r in resolved)
        print(f"side {side}  {resolved[0].source.modality}/{resolved[0].source.model} layer {resolved[0].layer}, "
              f"dim {resolved[0].dim}, {total} rows")
        for r in resolved:
            print(f"          {r.source.dataset}/{r.source.unit}: {r.n_rows} rows")
    n, m = sum(r.n_rows for r in resolved_a), sum(r.n_rows for r in resolved_b)
    d_mapped = min(resolved_a[0].dim, resolved_b[0].dim)
    clusters, cap = effective_num_clusters(config.params, n, m)
    print(f"clusters {clusters}" + (f" ({cap})" if cap else ""))
    low, high = qap_seconds_estimate(clusters)
    restarts = config.params["num_restarts"]
    per_seed = restarts * high / workers
    span = _duration(high) if _duration(low) == _duration(high) else f"{_duration(low)} to {_duration(high)}"
    print(f"matching about {span} per restart, up to {_duration(per_seed)} per seed "
          f"for {restarts} restarts on {workers} worker{'s' if workers > 1 else ''} (rough, measured on E5-2697 nodes)")
    if per_seed > 3600:
        print(f"WARNING the cluster matching alone may take {_duration(per_seed)} per seed: it grows with C^4 "
              f"(see AGENTS.md A2); lower params.num_clusters, add --workers, or raise --time")
    pairs = min(n, m, config.params["batch_size"])
    if pairs < d_mapped:
        print(f"WARNING underdetermined: at most {pairs} pseudo-pairs per Procrustes step for a {d_mapped}-d map")
    print(f"memory  about {memory_estimate_gb(resolved_a, resolved_b, config.params, workers):.1f} GB peak "
          f"(rough, {workers} worker{'s' if workers > 1 else ''})")
    for seed in seeds:
        state, reason = seed_state(alignment_dir / seed_dir_name(seed), fingerprint(config, resolved_a, resolved_b,
                                                                                  seed))
        label = {"absent": "to fit", "finished": "finished", "mismatch": f"MISMATCH ({reason})"}[state]
        print(f"seed    {seed}: {label}")
    state, reason = projection_state(alignment_dir, config, resolved_a, resolved_b)
    print(f"{PROJECTION_FILE} {PROJECTION_LABELS.get(state) or f'MISMATCH ({reason})'}")


def slurm_seconds(text: str) -> int | None:
    """Seconds of a Slurm time limit (``MM``, ``MM:SS``, ``HH:MM:SS``, ``D-HH``, ``D-HH:MM``, ``D-HH:MM:SS``)."""
    try:
        days, _, rest = text.rpartition("-")
        parts = [int(p) for p in rest.split(":")]
        if days:
            parts = (parts + [0, 0])[:3]  # after a day count the first field is hours
            hours, minutes, seconds = parts
        elif len(parts) == 3:
            hours, minutes, seconds = parts
        else:
            hours, (minutes, seconds) = 0, (parts + [0])[:2]
        return ((int(days or 0) * 24 + hours) * 60 + minutes) * 60 + seconds
    except ValueError:
        return None


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def submit(args, config, config_text, name, alignment_dir, run_dir, resolved_a, resolved_b, seeds) -> int:
    indices, mismatched = [], []
    for seed in seeds:
        state, reason = seed_state(alignment_dir / seed_dir_name(seed),
                                   fingerprint(config, resolved_a, resolved_b, seed))
        if state == "mismatch" and not args.overwrite:
            mismatched.append(f"seed {seed}: {reason}")
        elif state != "finished" or args.overwrite:
            indices.append(config.seeds.index(seed))
    state, reason = projection_state(alignment_dir, config, resolved_a, resolved_b)
    if state == "mismatch" and not args.overwrite:
        mismatched.append(reason)
    if mismatched:
        print("not submitting: finished folders that were fitted from other inputs exist (use --overwrite):\n  "
              + "\n  ".join(mismatched), file=sys.stderr)
        return 1
    if not indices:
        print("every seed is finished; nothing to submit (use --overwrite to refit)")
        if state != "current":
            print(f"{PROJECTION_FILE} is {state}: run without --submit to write it (no fitting, seconds)")
        return 0
    n, m = sum(r.n_rows for r in resolved_a), sum(r.n_rows for r in resolved_b)
    clusters, _ = effective_num_clusters(config.params, n, m)
    need = config.params["num_restarts"] * qap_seconds_estimate(clusters)[1] / args.workers
    limit = slurm_seconds(args.time)
    if limit is not None and need > limit:  # rough, so a warning, not a refusal
        print(f"WARNING with C = {clusters} the cluster matching alone may take up to {_duration(need)} per seed, "
              f"more than --time {args.time}; raise --time (DEADLINE above 60 min, root AGENTS.md D2), add --workers, "
              f"or lower params.num_clusters (AGENTS.md A2)", file=sys.stderr)
    logs = run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    # the jobs read a snapshot, so editing the YAML after submitting cannot change what they fit or which seed an
    # array index means
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    snapshot = run_dir / f"config.submitted-{stamp}-{os.getpid()}.yaml"
    snapshot.write_text(config_text)
    env = {"ALIGN_CONFIG": str(snapshot.resolve()), "ALIGN_RUN_DATE": args.run_date,
           "ALIGN_WORKERS": str(args.workers), "ALIGN_REPO": str(REPO_DIR), "ALIGN_PYTHON": args.python,
           "ALIGN_OVERWRITE": "1" if args.overwrite else "0", "ALIGN_RUNS_DIR": str(args.runs_dir.resolve())}
    if any("," in v for v in env.values()):
        raise SystemExit("paths passed to the job must not contain ',' (sbatch --export splits on it)")
    cmd = [
        "sbatch", f"--job-name=align_{name[:40]}", f"--array={','.join(map(str, indices))}",
        f"--partition={args.partition}", f"--time={args.time}", f"--cpus-per-task={args.cpus}", f"--mem={args.mem}",
        f"--output={logs}/%x_%A_%a.log", f"--error={logs}/%x_%A_%a.log",
        "--export=ALL," + ",".join(f"{k}={v}" for k, v in env.items()),
    ]
    if args.partition.upper().startswith("DEADLINE"):  # AGENTS.md D2
        cmd.append("--comment=Collaboration results")
    if args.test_only:
        cmd.append("--test-only")
    cmd.append(str(SBATCH_SCRIPT))
    print(shlex.join(cmd))
    returncode = subprocess.run(cmd).returncode
    if args.test_only or returncode != 0:  # nothing was submitted, so no job will read the snapshot
        snapshot.unlink(missing_ok=True)
    return returncode


def main(argv=None) -> int:
    args = parse_args(argv)
    os.umask(0o002)  # shared folders stay group-writable for <group> (AGENTS.md D4)
    progress = Progress()
    previous_handler = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return _main(args, progress)
    except Terminated as error:
        print(f"{error}: recording unfinished seeds as failed", file=sys.stderr)
        if progress.run_dir is not None:
            for seed in progress.seeds:
                if seed not in progress.closed:
                    progress.record(seed, {**progress.base, "seed": seed, "at": now_utc(), "status": "failed",
                                           "error": str(error)})
        return 143
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


def _main(args, progress: Progress) -> int:
    try:  # a bad config or a missing store entry is a usage error: one line, no traceback
        config, config_text = load_config(args.config)
        resolved_a, resolved_b = config.a.resolve(), config.b.resolve()
        name = name_of(config, resolved_a, resolved_b)
    except (ValueError, FileNotFoundError) as error:
        print(f"{args.config}: {error}", file=sys.stderr)
        return 2
    alignment_dir = alignments_root() / name
    seeds = selected_seeds(config, args)
    if args.dry_run:
        print_plan(name, alignment_dir, resolved_a, resolved_b, config, seeds, args.workers)
        return 0
    run_dir = run_dir_for(args.runs_dir, args.run_date, name)
    if args.submit:
        return submit(args, config, config_text, name, alignment_dir, run_dir, resolved_a, resolved_b, seeds)
    command = shlex.join(getattr(sys, "orig_argv", [sys.executable, *sys.argv]))
    progress.base = {"name": name, "command": command, "slurm": slurm_ids()}
    progress.seeds, progress.run_dir = list(seeds), run_dir
    return run_seeds(args, config, config_text, name, alignment_dir, run_dir, resolved_a, resolved_b, seeds,
                     progress)


def run_seeds(args, config, config_text, name, alignment_dir, run_dir, resolved_a, resolved_b, seeds,
              progress: Progress) -> int:
    write_run_record(run_dir, config_text, name, alignment_dir, config.seeds,
                     {"a": side_summary(config.a, resolved_a), "b": side_summary(config.b, resolved_b)})
    base = progress.base = {**progress.base, "git": git_state()}
    pending, skipped, failed = [], [], 0
    for seed in seeds:
        seed_dir = alignment_dir / seed_dir_name(seed)
        recovered = recover_stale(seed_dir)
        if recovered["restored"]:
            print(f"seed {seed}: restored {seed_dir} from an overwrite that was killed half-way")
        fp = fingerprint(config, resolved_a, resolved_b, seed)
        state, reason = seed_state(seed_dir, fp)
        event = {**base, "seed": seed, "output": str(seed_dir), "at": now_utc()}
        if state == "mismatch" and not args.overwrite:
            print(f"seed {seed}: {reason}", file=sys.stderr)
            progress.record(seed, {**event, "status": "failed", "error": reason})
            failed += 1
        elif state == "finished" and not args.overwrite:
            print(f"seed {seed}: finished folder exists, skipped ({seed_dir})")
            progress.record(seed, {**event, "status": "skipped"})
            skipped.append(seed_dir)
        else:
            pending.append((seed, seed_dir, fp))
    projection_fp = fingerprint(config, resolved_a, resolved_b, 0)  # the seed is dropped in projection.json
    if not args.overwrite:
        try:
            check_projection(alignment_dir, projection_fp)
        except ProjectionMismatch as error:  # the folder belongs to other inputs: fit nothing into it
            print(error, file=sys.stderr)
            for seed, seed_dir, _ in pending:
                progress.record(seed, {**base, "seed": seed, "output": str(seed_dir), "at": now_utc(),
                                       "status": "failed", "error": str(error)})
            return 1
    if skipped:  # finished seeds: write projection.json from their shapes if it is missing or stale (backfill)
        try:
            projection = build_projection(name, config, resolved_a, resolved_b, projection_fp,
                                          shapes_of_seed(skipped[0]))
            if write_projection(alignment_dir, projection, args.overwrite) == "written":
                print(f"wrote {alignment_dir / PROJECTION_FILE}")
        except (OSError, ValueError, KeyError) as error:
            print(f"could not write {PROJECTION_FILE}: {type(error).__name__}: {error}", file=sys.stderr)
            failed += 1
    if not pending:
        return 1 if failed else 0

    from alignment_pipeline.features import load_side  # imported late: --dry-run and skips need no data
    from alignment_pipeline.fit import fit_geowarp, prepare_a

    try:
        side_a, side_b = load_side(resolved_a), load_side(resolved_b)
        prepared = prepare_a(side_a.X, side_b.X.shape[1])  # the PCA, if any, once for all seeds
    except Exception as error:
        traceback.print_exc()
        for seed, seed_dir, _ in pending:
            progress.record(seed, {**base, "seed": seed, "output": str(seed_dir), "at": now_utc(),
                                   "status": "failed", "error": f"loading: {type(error).__name__}: {error}"})
        return 1
    print(f"loaded A {side_a.X.shape}, B {side_b.X.shape}")
    for seed, seed_dir, fp in pending:
        status = {**base, "seed": seed, "output": str(seed_dir), "started": now_utc()}
        progress.record(seed, {**status, "status": "running", "at": status["started"]})
        try:
            result = fit_geowarp(side_a.X, side_b.X, config.params, seed, args.workers, args.verbose, prepared)
            for warning in result.info["warnings"]:
                print(f"seed {seed}: WARNING {warning}", file=sys.stderr)
            info = build_info(name, config, resolved_a, resolved_b, seed, fp, result.info,
                              {"a": side_a.n_zero_rows, "b": side_b.n_zero_rows}, args.workers)
            written = write_alignment(seed_dir, result.alignment, info, side_a.rows, side_b.rows, args.overwrite)
            if not written:  # another process finished this seed while we were fitting
                check_existing(seed_dir, fp)
            else:  # every seed writes the same bytes; the first one creates the file
                write_projection(alignment_dir, build_projection(name, config, resolved_a, resolved_b, fp,
                                                                 result.info), args.overwrite)
            state = "done" if written else "skipped"
            print(f"seed {seed}: {state} in {result.info['fit_seconds']} s -> {seed_dir}")
            progress.record(seed, {**status, "status": state, "at": now_utc(),
                                   "fit_seconds": result.info["fit_seconds"], "warnings": result.info["warnings"]})
        except Exception as error:  # record and continue with the other seeds (Terminated is not an Exception)
            traceback.print_exc()
            progress.record(seed, {**status, "status": "failed", "at": now_utc(),
                                   "error": f"{type(error).__name__}: {error}"})
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":  # required: num_workers > 1 spawns processes
    sys.exit(main())
