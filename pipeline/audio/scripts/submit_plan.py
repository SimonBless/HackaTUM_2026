"""Submit every embedding run of configs/embedding_plan.yaml that is not done yet to the atcremers Slurm cluster.

    python -I pipeline/audio/scripts/submit_plan.py --dry-run
    python -I pipeline/audio/scripts/submit_plan.py --run 2026-11-28_embed-grid

- Window tables (windows.parquet) are made here first, so parallel jobs never race to write them.
- Small runs: one GPU job per (dataset, model) with all its windows (partition NORMAL).
- Large runs (> PART_WINDOWS windows for one window): one GPU job per part (a slice of the dataset's shards); once
  all parts are done, a CPU job joins them (`embed_wds.py --finalize`). Same files as a single run.
- The QOS allows only ~20 queued+running jobs per user, so each call fills the free slots in plan order and stops.
  Call it repeatedly (scripts/feed_slurm.sh does, every few minutes) until nothing is left.
- Skips runs that are done and jobs already queued/running under the same name.
- Annotations (plan `annotations`, e.g. animal_clap2l from clap2_large): once the model is done for a (dataset,
  window) and annotations/<name>.parquet is missing, one CPU job per dataset (`ann_<name>_<dataset>`) runs the
  annotation script for those windows. These jobs go first (they take minutes and unblock filtering).
Sbatch files, logs and jobs.tsv go to pipeline/audio/runs/<run>/ (logs are git-ignored).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/audio (audio_pipeline)

import argparse  # noqa: E402
import getpass  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402

import yaml  # noqa: E402

from audio_pipeline import emb_store as es  # noqa: E402
from audio_pipeline.wds import WEBDATASETS  # noqa: E402
from hackatum.paths import REPO_ROOT  # noqa: E402

HERE = Path(__file__).resolve().parent
AUDIO = HERE.parent
PLAN = AUDIO / "configs" / "embedding_plan.yaml"
ENVS = Path(os.environ.get("HK_ENV_ROOT", Path.home() / "miniconda3" / "envs"))  # shared: ~/miniconda3/envs


def env_python(m: dict) -> Path:
    """Python of a plan model's env: `env` is a name under ENVS or an absolute env path."""
    e = Path(m["env"])
    return (e if e.is_absolute() else ENVS / e) / "bin" / "python"
PART_WINDOWS = 50_000
MAX_QUEUED = 20  # QOSMaxSubmitJobPerUserLimit measured 2026-11-28 (each array task counts)
GPU_GENS = "GPU_GEN:TURING|GPU_GEN:AMPERE|GPU_GEN:ADA|GPU_GEN:HOPPER|GPU_GEN:BLACKWELL"  # no Pascal
GPU = "#SBATCH --gres=gpu:1\n#SBATCH --constraint=" + GPU_GENS  # any Turing-or-newer card (>= 16 GB); no Pascal


def header(name, log, gpu=True, time_limit="01:00:00", cpus=4, mem="32G", nice=0, array=None, dep=None,
           gpu_mem=None):
    gres = GPU
    if gpu and gpu_mem:  # plan `gpu_mem: 48` -> only cards with at least that much memory
        sizes = [m for m in (16, 24, 48, 96) if m >= int(gpu_mem)]
        # memory AND generation: GPU_MEM alone also admits 24 GB Pascal P6000s, which our CUDA builds cannot run on
        gres = ("#SBATCH --gres=gpu:1\n#SBATCH --constraint=(" + "|".join(f"GPU_MEM:{m}" for m in sizes) + ")&("
                + GPU_GENS + ")")
    lines = ["#!/bin/bash", f"#SBATCH --job-name={name}", "#SBATCH --nodes=1", "#SBATCH --ntasks=1",
             gres if gpu else "#SBATCH --gres=gpu:0", f"#SBATCH --cpus-per-task={cpus}", f"#SBATCH --mem={mem}",
             f"#SBATCH --time={time_limit}", "#SBATCH --partition=NORMAL", "#SBATCH --requeue",
             f"#SBATCH --nice={nice}", f"#SBATCH --output={log}", f"#SBATCH --error={log}"]
    if array:
        lines.append(f"#SBATCH --array={array}")
    if dep:
        lines.append(f"#SBATCH --dependency=afterok:{dep}")
        lines.append("#SBATCH --kill-on-invalid-dep=yes")
    return "\n".join(lines) + "\n"


def body(m, args, script="embed_wds.py"):
    extra = f"{m['extra_path']}:" if m.get("extra_path") else ""
    return f"""set -euo pipefail
umask 002
cd {REPO_ROOT}
export PYTHONPATH={extra}{REPO_ROOT / 'src'}:{AUDIO}
export HF_HUB_CACHE=~/models/hf-hub HF_HUB_OFFLINE=1
echo "host $(hostname) gpu $(nvidia-smi -L 2>/dev/null | head -1) start $(date)"
{env_python(m)} -s {HERE / script} {args}
echo "end $(date)"
"""


COORD = Path(os.environ.get("HK_EMB_COORD", os.path.expanduser("~/embeddings/coordination")))
ME = getpass.getuser()


def load_assignments() -> dict:
    """{user: scope} from COORD/assignments.yaml (re-read on every call, so edits take effect at the next loop)."""
    p = COORD / "assignments.yaml"
    return (yaml.safe_load(p.read_text()) or {}).get("users") or {} if p.exists() else {ME: {"datasets": "all"}}


def in_scope(scope: dict, ds: str, model: str) -> bool:
    """A user's scope: datasets/models (all | list) minus exclude_datasets/exclude_models, plus any scopes listed
    under `also` (e.g. one extra dataset x model taken over from another user)."""
    def pick(key, value):
        v = scope.get(key, "all")
        return v == "all" or value in (v or [])
    base = (pick("datasets", ds) and pick("models", model) and ds not in (scope.get("exclude_datasets") or [])
            and model not in (scope.get("exclude_models") or []))
    return base or any(in_scope(extra, ds, model) for extra in scope.get("also") or [])


def queued_names(users) -> set[str]:
    """Job names queued or running for any coordinated user (so two users never run the same job)."""
    out = subprocess.run(["squeue", "-u", ",".join(sorted(set(users) | {ME})), "-h", "-o", "%j"],
                         capture_output=True, text=True).stdout
    return set(out.split())


MAX_FAILS = 3  # a job name that failed this often in the last 6 h is not resubmitted (fix the cause first)
FAILS_SINCE = os.environ.get("HK_FAILS_SINCE", "2026-11-28T20:03:00")  # ignore failures from before the last fix


def recent_failures() -> dict[str, int]:
    since = max(datetime.now() - timedelta(hours=6), datetime.fromisoformat(FAILS_SINCE)).strftime("%Y-%m-%dT%H:%M:%S")
    out = subprocess.run(["sacct", "-u", ME, "-S", since, "-X", "-n", "-P", "--format=JobName,State"],
                         capture_output=True, text=True).stdout
    fails: dict[str, int] = {}
    for line in out.splitlines():
        name, _, state = line.partition("|")
        if state.split()[0:1] and state.split()[0] in ("FAILED", "OUT_OF_MEMORY", "NODE_FAIL"):
            fails[name] = fails.get(name, 0) + 1
    return fails


def my_queue() -> tuple[int, int]:
    out = subprocess.run(["squeue", "-u", ME, "-h", "-o", "%t %j"], capture_output=True, text=True).stdout.split("\n")
    rows = [line.split() for line in out if line.strip()]
    mine = [r for r in rows if len(r) == 2 and r[1].startswith(("emb_", "fin_", "ann_"))]
    return sum(r[0] == "R" for r in mine), sum(r[0] != "R" for r in mine)


def heartbeat(run: str, scope, submitted: int, waiting: int, note: str = "") -> None:
    """COORD/workers/<user>.json: what this feeder does, for the other workers and the status dashboard."""
    running, pending = my_queue()
    d = COORD / "workers"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{ME}.{os.getpid()}.json"
    tmp.write_text(json.dumps(dict(user=ME, host=socket.gethostname(), run=run, scope=scope, running=running,
                                   pending=pending, submitted_last_round=submitted, waiting_in_scope=waiting,
                                   note=note, updated=datetime.now(timezone.utc).isoformat(timespec="seconds")),
                              indent=1) + "\n")
    os.chmod(tmp, 0o664)
    os.replace(tmp, d / f"{ME}.json")


def sbatch(path: Path, dry: bool) -> str:
    if dry:
        return "DRY"
    r = subprocess.run(["sbatch", "--parsable", str(path)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"sbatch {path.name}: {r.stderr.strip()}")
    return r.stdout.strip().split(";")[0]


_COUNTS: dict = {}


def window_counts(ds: str, w: str) -> tuple[int, int]:
    """(n_windows, n_shards) from window.json / the webdataset's info.json (small files); the window table is
    created first if missing, so jobs never race on it. Reading the parquet every loop took ~20 min on the NAS."""
    if (ds, w) not in _COUNTS:
        spec_p = es.window_dir(ds, w) / "window.json"
        if not spec_p.exists():
            es.make_windows(ds, w)
        spec = json.loads(spec_p.read_text())
        info = json.loads((WEBDATASETS / ds / "info.json").read_text())
        _COUNTS[(ds, w)] = (int(spec["n_windows"]), int(info["n_shards"]))
    return _COUNTS[(ds, w)]


def candidates(plan, only_datasets=None, only_models=None):
    """Jobs still needed, in priority order: (name, kind, dataset, model dict, windows, nparts, part, nice)."""
    datasets = [d if isinstance(d, str) else d["name"] for d in plan["datasets"]
                if isinstance(d, str) or d.get("status") != "pending"]
    postponed_ds = {d["name"] for d in plan["datasets"] if isinstance(d, dict) and d.get("status") == "postponed"}
    out = []
    for prio, ds in enumerate(datasets):
        if (only_datasets and ds not in only_datasets) or not (WEBDATASETS / ds / "info.json").exists():
            continue
        nice = prio * 100
        for m in plan["models"]:
            if m.get("wrapper") is False or m.get("postponed") or (only_models and m["name"] not in only_models):
                continue
            if ds in postponed_ds and not m.get("run_on_postponed"):  # postponed datasets: only flagged models
                continue
            if (m.get("datasets") and ds not in m["datasets"]) or not env_python(m).exists():
                continue
            held = {w for h in plan.get("hold", []) if h["dataset"] == ds
                    and m["name"] in h.get("models", [m["name"]]) for w in h["windows"]}
            small = []
            for w in plan["windows"]:
                if w in held or (es.model_dir(ds, w, m["name"]) / "meta.json").exists():
                    continue
                n_win, n_shards = window_counts(ds, w)
                if n_win <= PART_WINDOWS:
                    small.append(w)
                    continue
                nparts = min(n_shards, math.ceil(n_win / PART_WINDOWS))
                pdir = es.model_dir(ds, w, m["name"]).with_name(m["name"] + ".parts")
                todo = [i for i in range(nparts) if not (pdir / f"part_{i:03d}" / "done.json").exists()]
                if todo:
                    out += [(f"emb_{ds}_{w}_{m['name']}_p{i:03d}", "part", ds, m, [w], nparts, i, nice) for i in todo]
                else:
                    out.append((f"fin_{ds}_{w}_{m['name']}", "finalize", ds, m, [w], nparts, None, nice))
            if small:
                out.append((f"emb_{ds}_{m['name']}", "small", ds, m, small, 1, None, nice))
    return out


def annotation_candidates(plan, only_datasets=None):
    """Annotation jobs whose model is done but whose output is missing: (name, "annotate", dataset, ann dict,
    windows, 1, None, nice)."""
    datasets = [d if isinstance(d, str) else d["name"] for d in plan["datasets"]
                if isinstance(d, str) or d.get("status") != "pending"]
    postponed_ds = {d["name"] for d in plan["datasets"] if isinstance(d, dict) and d.get("status") == "postponed"}
    out = []
    for ann in plan.get("annotations") or []:
        if not env_python(ann).exists():
            continue
        model = next((m for m in plan["models"] if m["name"] == ann["model"]), {})
        for prio, ds in enumerate(datasets):
            if (only_datasets and ds not in only_datasets) or (ds in postponed_ds and not model.get("run_on_postponed")):
                continue
            ws = [w for w in plan["windows"] if (es.model_dir(ds, w, ann["model"]) / "meta.json").exists()
                  and not all((es.window_dir(ds, w) / "annotations" / f"{ann['name']}.{ext}").exists()
                              for ext in ("parquet", "json"))]
            if ws:
                out.append((f"ann_{ann['name']}_{ds}", "annotate", ds, ann, ws, 1, None, prio * 100))
    return out


def main() -> None:
    os.umask(0o002)  # everything we write is shared with the shared group
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=time.strftime("%Y-%m-%d") + "_embed-grid")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--exclude-models", nargs="*", default=[], help="models run elsewhere (e.g. the workstation GPU)")
    ap.add_argument("--max-queued", type=int, default=MAX_QUEUED, help="QOS cap on queued+running jobs per user")
    a = ap.parse_args()
    plan = yaml.safe_load(PLAN.read_text())
    run = AUDIO / "runs" / a.run
    (run / "sbatch").mkdir(parents=True, exist_ok=True)
    (run / "logs").mkdir(parents=True, exist_ok=True)
    assignments = load_assignments()
    scope = assignments.get(ME)
    if scope is None:
        print(f"{ME} has no entry in {COORD / 'assignments.yaml'}: add yourself (see docs/RUN_ON_SLURM.md)")
        heartbeat(a.run, None, 0, 0, "not in assignments.yaml")
        return
    queued = queued_names(assignments)
    anns = [c for c in annotation_candidates(plan, a.datasets)
            if c[0] not in queued and in_scope(scope, c[2], c[3]["model"])]
    cands = anns + [c for c in candidates(plan, a.datasets, a.models)
             if c[0] not in queued and in_scope(scope, c[2], c[3]["name"])
             and not (c[3]["name"] in a.exclude_models and c[2] not in plan.get("cluster_only", []))]
    fails = recent_failures()
    broken = sorted(c[0] for c in cands if fails.get(c[0], 0) >= MAX_FAILS)
    cands = [c for c in cands if fails.get(c[0], 0) < MAX_FAILS]
    if broken:
        print(f"skipping {len(broken)} job(s) that failed >= {MAX_FAILS}x in 6 h: {', '.join(broken[:5])}"
              + (" ..." if len(broken) > 5 else ""), flush=True)
    running, pending = my_queue()
    slots = max(0, a.max_queued - running - pending)
    submitted = []
    for name, kind, ds, m, ws, nparts, part, nice in cands[:slots]:
        f = run / "sbatch" / f"{name}.sbatch"
        if kind == "annotate":
            text = header(name, run / "logs" / f"{name}_%j.log", gpu=False, time_limit="02:00:00", cpus=4,
                          mem="32G", nice=nice) + body(m, f"{ds} --windows {' '.join(ws)}", script=m["script"])
        elif kind == "finalize":
            text = header(name, run / "logs" / f"{name}_%j.log", gpu=False, time_limit="04:00:00", cpus=2,
                          mem="16G", nice=nice) + body({"env": "hk-audio"}, f"{ds} --models {m['name']} --windows {ws[0]} "
                                                                   f"--nparts {nparts} --finalize")
        else:
            extra = f" --nparts {nparts} --part {part}" if kind == "part" else ""
            text = header(name, run / "logs" / f"{name}_%j.log", nice=nice, gpu_mem=m.get("gpu_mem"),
                          time_limit="02:00:00" if kind == "part" else "01:00:00") + \
                body(m, f"{ds} --models {m['name']} --windows {' '.join(ws)}{extra} --no-catalog")
        f.write_text(text)
        try:
            jid = sbatch(f, a.dry_run)
        except RuntimeError as e:
            if "MaxSubmit" in str(e):
                break
            raise
        submitted.append((jid, name, " ".join(ws)))
    with open(run / "jobs.tsv", "a") as fh:
        for jid, name, what in submitted:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M')}\t{jid}\t{name}\t{what}\n")
    heartbeat(a.run, scope, len(submitted), len(cands) - len(submitted),
              f"{len(broken)} job(s) skipped after repeated failures" if broken else "")
    print(f"{time.strftime('%H:%M')} queued {running + pending}, submitted {len(submitted)}, still waiting "
          f"{len(cands) - len(submitted)}{' (dry run)' if a.dry_run else ''}", flush=True)
    for jid, name, what in submitted[:5]:
        print(f"  {jid} {name} {what}")


if __name__ == "__main__":
    main()
