#!/usr/bin/env python
"""Score one projection on one benchmark: top-1 and top-5 accuracy of the nearest class text (PRD).

    validate.py --projection <name> --benchmark <name> --check     what is needed, what exists; writes nothing
    validate.py --projection <name> --benchmark <name>             score every finished seed
    validate.py --benchmark <name> --print-classes                 the class names, as a YAML list
    validate.py --projection <name> --benchmark <name> --claim     take the cell (--release gives it back)

Exit codes: 0 done or ready, 2 an embedding is missing or in progress, 3 the cell is claimed by another agent.
Results go to ``$HK_VALIDATION/<projection>/<benchmark>/`` (default ~/embeddings/validation).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

STAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_DIR))

from validation_pipeline import output, scoring, store  # noqa: E402
from validation_pipeline.benchmark import load_benchmark  # noqa: E402
from validation_pipeline.projection import (  # noqa: E402
    Projection, finished_seeds, foreign_seeds, model_pair, projection_dir)

NOT_READY, CLAIMED = 2, 3


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(STAGE_DIR), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def print_check(pair, benchmark, rec, checks) -> bool:
    print(f"projection  {pair.name}")
    print(f"            audio {pair.audio_model} L{pair.audio_layer:02d}  ->  text {pair.text_model} "
          f"L{pair.text_layer:02d}; fitted on windows: {', '.join(pair.fit_windows)}")
    print(f"benchmark   {benchmark.name}: {benchmark.dataset}, {benchmark.labelled_by}, "
          f"{len(rec.keys)} recordings, {len(rec.classes)} classes, {rec.n_unlabelled} without a label"
          + (f", {rec.n_other_label} with a label outside the classes" if rec.n_other_label else ""))
    for c in checks:
        print(f"  {c.state:<12} {c.entry.label()}" + (f"   ({c.note})" if c.note else ""))
        if c.state == store.MISSING:
            print(f"               create: {c.command}")
    return all(c.state == store.READY for c in checks)


def print_summary(summary: dict) -> None:
    for mode, m in summary["modes"].items():
        def cell(key):
            std = m[key]["std"]
            return f"{m[key]['mean']:.3f}" + (f" ± {std:.3f}" if std is not None else "")

        line = (f"  {mode:<12} top-1 {cell('top1')} (chance {m['chance_top1']:.3f})   "
                f"top-5 {cell('top5')} (chance {m['chance_top5']:.3f})")
        if "control_top1" in m:
            line += f"   random maps: top-1 {m['control_top1']:.3f} ± {m['control_top1_std']:.3f}"
        if "window_top1" in m:
            line += f"   single windows: top-1 {cell('window_top1')}"
        print(line)
        print(f"  {'':<12} {m['n_scored']} of {m['n_recordings']} recordings scored, {m['n_classes']} classes, "
              f"{m['in_fit_share']:.0%} of them in the projection's fit; seeds: {m.get('n_seeds', len(summary['seeds']))}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--projection", help="name under $HK_ALIGNMENTS, or a path to the projection folder")
    parser.add_argument("--benchmark", required=True, help="name in pipeline/validation/benchmarks/, or a YAML path")
    parser.add_argument("--check", action="store_true", help="only report what is needed and what exists")
    parser.add_argument("--print-classes", action="store_true", help="print the class names as a YAML list")
    parser.add_argument("--claim", action="store_true", help="only claim the cell")
    parser.add_argument("--release", action="store_true", help="only release the cell")
    parser.add_argument("--agent", default=None, help="who claims (default: $HK_AGENT; --claim/--release need one)")
    parser.add_argument("--seed", type=int, default=None, help="score one seed (default: every finished seed)")
    parser.add_argument("--n-control", type=int, default=100, help="random maps for the control (0 = none)")
    parser.add_argument("--overwrite", action="store_true", help="score again even if a result exists")
    args = parser.parse_args(argv)
    os.umask(0o002)

    benchmark = load_benchmark(args.benchmark)
    rec = scoring.benchmark_recordings(benchmark)
    if args.print_classes:
        sys.stdout.write(yaml.safe_dump(list(rec.classes), allow_unicode=True, default_flow_style=False))
        return 0
    if not args.projection:
        parser.error("--projection is required")
    pair = model_pair(args.projection)
    req = scoring.requirements(pair, benchmark)
    cell = output.cell_dir(pair.name, benchmark.name)
    named = bool(args.agent or os.environ.get("HK_AGENT"))
    if (args.claim or args.release) and not named:
        parser.error("--claim and --release need a name for the agent: --agent or $HK_AGENT")
    agent = output.agent_id(args.agent)  # without a name: this process only

    if args.release:
        print("released" if output.release(cell, agent) else f"not released: held by {output.read_claim(cell)}")
        return 0
    checks = scoring.check(req, benchmark, rec.classes, pair.name)
    if args.check:
        ready = print_check(pair, benchmark, rec, checks)
        held = output.read_claim(cell)
        if held:
            print(f"claimed by {held.get('agent')} since {held.get('since')}")
        return 0 if ready else NOT_READY
    held = output.claim(cell, agent)
    if held is not None:
        print(f"cell is claimed by {held.get('agent')} since {held.get('since')}; take another one")
        return CLAIMED
    if args.claim:
        print(f"claimed for {agent}: {cell}")
        return 0
    if not print_check(pair, benchmark, rec, checks):
        if named:  # the agent keeps the cell while it gets the embedding made
            print("\nnot scored: an embedding is missing or in progress (the claim is kept; --release gives it back)")
        else:  # a claim under a one-process name could not be used again: give the cell back
            output.release(cell, agent)
            print("\nnot scored: an embedding is missing or in progress")
        return NOT_READY

    try:  # whatever goes wrong from here on, the cell must not stay claimed
        all_seeds = finished_seeds(args.projection)
        foreign = foreign_seeds(args.projection)
        if foreign:
            print(f"not scored: seed folders {foreign} were fitted from other inputs than projection.json describes")
        if args.seed is not None and args.seed not in all_seeds:
            raise SystemExit(f"seed {args.seed} is not a finished seed of this projection ({all_seeds})")
        seeds = [args.seed] if args.seed is not None else all_seeds
        data = scoring.load_data(req, benchmark, pair)
        entries = {c.entry.label(): store.created(c.entry) for c in checks}
        expected = output.expected_fingerprints(args.projection, all_seeds, benchmark.sha256, entries)
        for seed in seeds:
            if not args.overwrite and output.seed_done(cell, seed, expected[seed], args.n_control):
                print(f"seed {seed}: already scored, skipped")
                continue
            projection = Projection.load(args.projection, seed)
            modes, frames = scoring.score_seed(projection, data, benchmark, args.n_control,
                                               np.random.default_rng([seed, 20261128]))
            output.write_seed(cell, seed, {
                "projection": pair.name, "benchmark": benchmark.name, "seed": seed, "modes": modes,
                "audio_model": pair.audio_model, "audio_layer": pair.audio_layer, "text_model": pair.text_model,
                "text_layer": pair.text_layer, "fit_windows": list(pair.fit_windows), "classes": rec.classes,
                "dataset": benchmark.dataset, "labelled_by": benchmark.labelled_by,
                "n_control": args.n_control, "fingerprint": expected[seed],
                "written": output.now(), "git_commit": git_commit(),
            }, frames)
            print(f"seed {seed}: " + ", ".join(f"{mode} top-1 {m['top1']:.3f} top-5 {m['top5']:.3f}"
                                               for mode, m in modes.items()))
        summary = output.write_summary(cell, expected)  # only seeds scored from the current inputs
        print()
        print_summary(summary)
        print(f"\nwrote {cell}")

        runs = Path(os.environ.get("HK_VALIDATION_RUNS", STAGE_DIR / "runs"))  # run records (root AGENTS.md D3)
        run = runs / f"{dt.date.today().isoformat()}_{pair.name}__{benchmark.name}"
        run.mkdir(parents=True, exist_ok=True)
        (run / "run.json").write_text(json.dumps({
            "command": shlex.join([sys.executable, *sys.argv]), "git_commit": git_commit(),
            "finished": output.now(), "agent": agent, "projection_dir": str(projection_dir(args.projection)),
            "output": str(cell), "seeds": seeds, "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "state": "done",
            "summary": summary,
        }, indent=1))
    finally:
        output.release(cell, agent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
