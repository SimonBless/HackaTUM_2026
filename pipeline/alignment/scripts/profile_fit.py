"""Time each step of a GeoWarP fit on real store features, to see how its cost grows with the cluster count C.

Runs upstream's own functions one by one, as ``WassersteinProcrustes.fit`` calls them:

* per restart: k-means of both batches, the QAP cost tensor (``graphical_model_costs``), the MPOpt model build
  (the Python loop that adds every edge), and the MPOpt solve;
* once: the Hungarian read-out and ``--refine-steps`` refinement steps (both independent of C).

Each step records wall time and peak resident memory (the kernel's peak counter is reset before every step). One
JSON line per step goes to stdout and to ``--out``, which is rewritten after every step, so a killed run keeps what
it measured.

    python -I pipeline/alignment/scripts/profile_fit.py \\
        --a audio:barkopedia_activity:1s:birdmae_large --b audio:barkopedia_activity:1s:perch_v2 \\
        --clusters 30 --restarts 2 --refine-steps 3 --out runs/<run>/c30.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_DIR))

import unpaired_rosetta  # noqa: E402,F401  first: pins MKL/ATen kernels before torch is imported
import torch  # noqa: E402
from unpaired_rosetta import WassersteinProcrustes  # noqa: E402
from unpaired_rosetta.determinism import torch_threads  # noqa: E402
from unpaired_rosetta.geometric_initialization import (  # noqa: E402
    GeometricInitialization, cka_matching_costs, kmeans_centers,
)
from unpaired_rosetta.linalg import center_and_normalize  # noqa: E402
from unpaired_rosetta.qap import MPOptQAPSolver, qap_objective  # noqa: E402
from unpaired_rosetta.randomness import Randomness  # noqa: E402

from alignment_pipeline.features import FeatureSource, load_side, resolve_side  # noqa: E402

RESULTS: list[dict] = []


def source(spec: str) -> FeatureSource:
    """``modality:dataset:unit:model[:layer]``"""
    parts = spec.split(":")
    if len(parts) not in (4, 5):
        raise SystemExit(f"expected modality:dataset:unit:model[:layer], got {spec!r}")
    return FeatureSource(*parts[:4], parts[4] if len(parts) == 5 else "default")


def memory_gb() -> dict:
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("VmRSS", "VmHWM"):
            fields[key] = round(int(value.split()[0]) / 2**20, 3)
    return {"rss_gb": fields.get("VmRSS"), "peak_rss_gb": fields.get("VmHWM")}


def reset_peak() -> None:
    try:
        Path("/proc/self/clear_refs").write_text("5")  # resets VmHWM to the current RSS (Linux >= 4.0)
    except OSError:
        pass


@contextmanager
def measure(out: Path, step: str, **extra):
    gc.collect()
    reset_peak()
    record = {"step": step, **extra}
    started = time.perf_counter()
    yield record
    record["seconds"] = round(time.perf_counter() - started, 3)
    record.update(memory_gb())
    RESULTS.append(record)
    print(json.dumps(record), flush=True)
    out.write_text(json.dumps({"meta": META, "steps": RESULTS}, indent=1))


META: dict = {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="side A, modality:dataset:unit:model[:layer]")
    parser.add_argument("--b", required=True, help="side B, same form")
    parser.add_argument("--clusters", type=int, nargs="+", required=True, help="C values, measured in this order")
    parser.add_argument("--restarts", type=int, default=1, help="restarts measured per C")
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--refine-steps", type=int, default=0, help="refinement steps to time (0: skip read-out too)")
    parser.add_argument("--seed", type=int, default=734796314)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    META.update({"argv": sys.argv, "host": platform.node(), "cpu": _cpu_model(), "torch_threads": None,
                 "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "cpus": os.environ.get("SLURM_CPUS_PER_TASK")})
    with torch_threads():
        META["torch_threads"] = torch.get_num_threads()
        with measure(args.out, "load") as record:
            side_a = load_side(resolve_side([source(args.a)]))
            side_b = load_side(resolve_side([source(args.b)]))
            x, y = torch.from_numpy(side_a.X), torch.from_numpy(side_b.X)
            x = center_and_normalize(x, x.mean(dim=0, keepdim=True))  # as WassersteinProcrustes._fit
            y = center_and_normalize(y, y.mean(dim=0, keepdim=True))
            record.update({"n_a": x.shape[0], "d_a": x.shape[1], "n_b": y.shape[0], "d_b": y.shape[1]})
        if x.shape[1] > y.shape[1]:
            raise SystemExit("side A is wider than side B; pick sources with d_A <= d_B (the stage would run a PCA)")

        randomness = Randomness(args.seed)
        correspondence = None
        for clusters in args.clusters:
            if clusters > min(x.shape[0], y.shape[0], args.batch_size):
                raise SystemExit(f"C={clusters} is more than the rows or the batch size")
            init = GeometricInitialization(clusters, args.restarts, args.batch_size)
            for index in range(args.restarts):
                restart = init.draw_restart(x.shape[0], y.shape[0], randomness)
                bx = x if restart.rows_x is None else x[restart.rows_x]
                by = y if restart.rows_y is None else y[restart.rows_y]
                tag = {"C": clusters, "restart": index, "b_a": bx.shape[0], "b_b": by.shape[0]}
                with measure(args.out, "kmeans_a", **tag):
                    centers_x = kmeans_centers(bx, clusters, restart.kmeans_seed_x)
                with measure(args.out, "kmeans_b", **tag):
                    centers_y = kmeans_centers(by, clusters, restart.kmeans_seed_y)
                cost_x, cost_y, linear = cka_matching_costs(centers_x, centers_y, None, None)
                solver_impl = MPOptQAPSolver()
                with measure(args.out, "qap_cost_tensor", **tag):
                    unary, pairwise = solver_impl.graphical_model_costs(cost_x, cost_y, linear)
                del unary, pairwise
                with measure(args.out, "qap_build", **tag) as record:  # includes the cost tensor again
                    solver = solver_impl.build(cost_x, cost_y, linear, restart.solver_seed)
                    record["edges"] = (clusters * (clusters - 1)) ** 2 // 2
                with measure(args.out, "qap_solve", **tag) as record:
                    permutation = solver_impl.permutation(solver.run(), clusters)
                    record["objective"] = qap_objective(cost_x, cost_y, permutation)
                    record["identity_objective"] = qap_objective(cost_x, cost_y, torch.arange(clusters))
                del solver
                cross = (centers_x / clusters).T @ centers_y[permutation]
                correspondence = cross if correspondence is None else correspondence + cross

        if args.refine_steps:
            aligner = WassersteinProcrustes(args.clusters[-1], args.restarts, args.batch_size, 0)
            with measure(args.out, "readout", rows=min(x.shape[0], y.shape[0]), block=args.batch_size):
                weight = aligner.readout(x, y, correspondence, None, None, randomness)
            for step in range(args.refine_steps):
                with measure(args.out, "refine_step", index=step, block=min(x.shape[0], y.shape[0], args.batch_size)):
                    weight = aligner.refinement_step(x, y, weight, None, None, randomness)
    return 0


def _cpu_model() -> str | None:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return None


if __name__ == "__main__":
    sys.exit(main())
