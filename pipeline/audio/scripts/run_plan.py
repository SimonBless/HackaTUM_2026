"""Run every embedding in configs/embedding_plan.yaml that is not done yet, in plan order, one model at a time.

    python -I pipeline/audio/scripts/run_plan.py --dry-run          # list what would run
    python -I pipeline/audio/scripts/run_plan.py --datasets zebra_finch --models perch_v2

For each (model, dataset) it calls scripts/embed_wds.py with the model's env (plan `env`), for all windows that are
not done and not held. Finished runs are skipped, so it can be re-run any time. Logs:
WORK/logs/embed/<dataset>__<model>.log. Status: scripts/status.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/audio (audio_pipeline)

import argparse  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402

import yaml  # noqa: E402

from audio_pipeline import emb_store as es  # noqa: E402
from audio_pipeline.wds import WEBDATASETS  # noqa: E402
from hackatum.paths import REPO_ROOT, WORK  # noqa: E402

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / "configs" / "embedding_plan.yaml"
ENVS = Path(os.environ.get("HK_ENV_ROOT", Path.home() / "miniconda3" / "envs"))  # shared: ~/miniconda3/envs


def env_python(m: dict) -> Path:
    """Python of a plan model's env: `env` is a name under ENVS or an absolute env path."""
    e = Path(m["env"])
    return (e if e.is_absolute() else ENVS / e) / "bin" / "python"


def todo(plan, only_datasets=None, only_models=None):
    """[(model dict, dataset, [windows])] still to run, dataset-major (plan order), then models in plan order."""
    datasets = [d if isinstance(d, str) else d["name"] for d in plan["datasets"]
                if isinstance(d, str) or d.get("status") != "pending"]
    postponed_ds = {d["name"] for d in plan["datasets"] if isinstance(d, dict) and d.get("status") == "postponed"}
    out = []
    for ds in datasets:
        for m in plan["models"]:
            if m.get("wrapper") is False or m.get("postponed") or (only_models and m["name"] not in only_models):
                continue
            if ds in postponed_ds and not m.get("run_on_postponed"):
                continue
            if not env_python(m).exists():
                continue
            if (only_datasets and ds not in only_datasets) or (m.get("datasets") and ds not in m["datasets"]):
                continue
            if not (WEBDATASETS / ds / "info.json").exists():
                continue
            held = {w for h in plan.get("hold", []) if h["dataset"] == ds
                    and m["name"] in h.get("models", [m["name"]]) for w in h["windows"]}
            ws = [w for w in plan["windows"] if w not in held
                  and not (es.model_dir(ds, w, m["name"]) / "meta.json").exists()]
            if ws:
                out.append((m, ds, ws))
    return out


def main() -> None:
    os.umask(0o002)  # everything we write is shared with the shared group
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--skip-cluster-only", action="store_true", help="leave plan `cluster_only` datasets to Slurm")
    a = ap.parse_args()
    plan = yaml.safe_load(PLAN.read_text())
    jobs = todo(plan, a.datasets, a.models)
    if a.skip_cluster_only:
        jobs = [j for j in jobs if j[1] not in plan.get("cluster_only", [])]
    for m, ds, ws in jobs:
        print(f"{m['name']:16s} {ds:24s} {' '.join(ws)}  (env {m['env']})", flush=True)
    if a.dry_run:
        return
    logs = WORK / "logs" / "embed"
    logs.mkdir(parents=True, exist_ok=True)
    base_env = dict(os.environ, PYTHONPATH=f"{REPO_ROOT / 'src'}:{HERE.parent}")
    for m, ds, ws in jobs:
        queued = subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True).stdout.split()
        if any(q.startswith(f"emb_{ds}_") and m["name"] in q for q in queued):
            print(f"skip {m['name']} {ds}: queued on Slurm", flush=True)
            continue
        py = env_python(m)
        env = dict(base_env, PYTHONPATH=f"{m['extra_path']}:{base_env['PYTHONPATH']}") if m.get("extra_path") \
            else base_env
        cmd = [str(py), "-s", str(HERE / "embed_wds.py"), ds, "--models", m["name"], "--windows", *ws,
               "--batch-size", str(a.batch_size)]
        with open(logs / f"{ds}__{m['name']}.log", "a") as log:
            print(f"start {m['name']} {ds} {ws}", flush=True)
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        print(f"{'ok' if rc == 0 else f'FAILED (exit {rc}), see log'}: {m['name']} {ds}", flush=True)


if __name__ == "__main__":
    main()
