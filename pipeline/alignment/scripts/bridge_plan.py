"""The bridge experiments as a plan: what is ready, what runs, what came out; submit what is ready; publish the page.

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -s pipeline/alignment/scripts/bridge_plan.py status              # one line per run
    $PY -s pipeline/alignment/scripts/bridge_plan.py submit [--dry-run]  # sbatch every run whose inputs are in the store
    $PY -s pipeline/alignment/scripts/bridge_plan.py publish             # bridge.json + bridge.html for the dashboard
    $PY -s pipeline/alignment/scripts/bridge_plan.py watch --every 300   # submit + publish in a loop until all is done

Plan: pipeline/alignment/configs/bridge_plan.yaml. A run has four steps: (1) the audio model's embeddings,
(2) the CLAP audio embeddings of the same clips, (3) the word vocabularies in CLAP's text tower, (4) the experiment
(dog_bridge.py). Steps 1-3 are read from the shared stores; this script only submits step 4. The page is served by
the fleet dashboard app (fleet/dashboard/server.py) from HK_FLEET_PUBLISH as /bridge.
"""

import argparse
import csv
import getpass
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
PLAN = REPO / "pipeline" / "alignment" / "configs" / "bridge_plan.yaml"
RUNS = REPO / "pipeline" / "alignment" / "runs"
PAGE = REPO / "pipeline" / "alignment" / "dog_bridge" / "dashboard" / "bridge.html"
WORK = Path(os.environ.get("HK_WORK", os.path.expanduser("~/embeddings")))
PUBLISH = Path(os.environ.get("HK_FLEET_PUBLISH", os.path.expanduser("~/dashboard/fleet")))
USERS = os.environ.get("HK_SQUEUE_USERS", os.environ.get("USER", ""))  # comma-separated Slurm users to watch
STEPS = [("src", "1 Audio model embeddings"), ("dst", "2 CLAP audio embeddings"), ("vocab", "3 Word vocabularies"),
         ("experiment", "4 Projection + word selection")]
FOCUS = {"prompt": "sound", "cands": "wn_rel", "y": "ridge"}   # the setting the page compares algorithms in
SHARED = RUNS / "2026-11-28_dog-bridge"                         # sbatch files and logs of jobs several runs share
WEBDATASETS = Path(os.environ.get("HK_WEBDATASETS", os.path.expanduser("~/datasets/wbs")))
ENV_ROOT = os.environ.get("HK_ENV_ROOT", os.path.expanduser("~/miniconda3/envs"))
# audio model -> (python of its env, smallest GPU in GB). Models not listed here are not embedded by this script.
MODEL_ENV = {
    "larger_clap_general": (os.path.expanduser("~/miniconda3/envs/hk-text/bin/python"), 16),
    "openwhistle_w2v2": (f"{ENV_ROOT}/hk-audio/bin/python", 16), "dolph2vec": (f"{ENV_ROOT}/hk-audio/bin/python", 16),
    "dog2vec": (f"{ENV_ROOT}/hk-audio/bin/python", 16), "birdmae_huge": (f"{ENV_ROOT}/hk-audio/bin/python", 16),
    "perch_v2": (f"{ENV_ROOT}/hk-perch/bin/python", 16), "animal2vec": (f"{ENV_ROOT}/hk-a2v/bin/python", 48),
    "wham": (os.path.expanduser("~/miniconda3/envs/hk-wham/bin/python"), 16),   # verified 2026-11-28 (pipeline/preprocessing/runs/2026-11-28_wham-verify)
}
GPU_GENS = "GPU_GEN:TURING|GPU_GEN:AMPERE|GPU_GEN:ADA|GPU_GEN:HOPPER|GPU_GEN:BLACKWELL"   # no Pascal cards


def plan() -> list[dict]:
    p = yaml.safe_load(PLAN.read_text())
    runs = []
    for r in p["runs"]:
        r = {**p["defaults"], **r}
        r.setdefault("test", r["fit"])
        data = r["fit"] if r["test"] == r["fit"] else f"{r['fit']}-to-{r['test']}"
        r.setdefault("name", f"{r['date']}_bridge_{data}_{r['src']}")
        r.setdefault("job", f"align_bridge_{data}_{r['src']}")
        r["manual_embedding"] = p.get("manual_embedding", [])
        runs.append(r)
    return runs


def queue() -> list[tuple[str, str, str]]:
    out = subprocess.run(["squeue", "-u", USERS, "-h", "-o", "%i|%t|%j"], capture_output=True, text=True).stdout
    return [tuple(line.split("|", 2)) for line in out.splitlines() if line.count("|") >= 2]


def jobs_text(jobs) -> str:
    run, pend = [j for j in jobs if j[1] == "R"], [j for j in jobs if j[1] != "R"]
    return ", ".join(x for x in (f"{len(run)} running" if run else "", f"{len(pend)} queued" if pend else "") if x) + \
        f" (job {jobs[0][0]}{'…' if len(jobs) > 1 else ''})"


def emb_job(ds: str, window: str, model: str) -> str:
    return f"emb_{ds}_{window}_{model}"


def audio_entry(ds: str, window: str, model: str, q, manual=()) -> dict:
    d = WORK / "audio" / ds / window / model
    entry = f"audio/{ds}/{window}/{model}"
    if (d / "meta.json").exists():
        return {"entry": entry, "state": "done", "detail": ""}
    pat = re.compile(rf"^(emb|fin)_{re.escape(ds)}_({re.escape(window)}_)?{re.escape(model)}(_p\d+)?$")
    jobs = [j for j in q if pat.match(j[2])]
    parts = d.with_name(model + ".parts")
    done = len(list(parts.glob("part_*/done.json"))) if parts.is_dir() else 0
    progress = f"{done} parts finished; " if parts.is_dir() else ""
    if jobs:
        return {"entry": entry, "state": "running", "detail": progress + jobs_text(jobs)}
    if not (WEBDATASETS / ds / "info.json").exists():
        wds = [j for j in q if j[2] in (f"wds_{ds}",) or (j[2].startswith("dl_") and ds in j[2])]
        return {"entry": entry, "state": "running" if wds else "waiting",
                "detail": f"the webdataset of {ds} is not built yet" + (f": {jobs_text(wds)}" if wds else "")}
    if model not in MODEL_ENV or not Path(MODEL_ENV[model][0]).exists():
        return {"entry": entry, "state": "waiting", "detail": f"the environment of {model} is not ready yet"}
    logs = sorted((SHARED / "logs").glob(f"{emb_job(ds, window, model)}_*.log"), key=lambda p: p.stat().st_mtime)
    if len(logs) >= 3:
        tail = [x for x in logs[-1].read_text().strip().splitlines() if x.strip()][-1][:200]
        return {"entry": entry, "state": "blocked", "detail": f"3 embedding jobs failed ({logs[-1].name}): {tail}"}
    if ds in manual:
        return {"entry": entry, "state": "todo", "detail": progress + "large dataset: embedded in parts, submitted by hand"}
    return {"entry": entry, "state": "todo", "detail": "no job queued: this script submits one GPU job", "submit": [ds, window, model]}


def vocab_entry(vocab: str, prompt: str, enc: str, q) -> dict:
    entry = f"vocab/{vocab}/{prompt}/{enc}"
    if (WORK / "vocab" / vocab / prompt / f"{enc}.npy").exists():
        return {"entry": entry, "state": "done", "detail": ""}
    jobs = [j for j in q if j[2].startswith("text_vocab")]
    return {"entry": entry, "state": "running" if jobs else "todo",
            "detail": jobs_text(jobs) if jobs else "no job queued: needs embed_vocab.py"}


def step(key, items) -> dict:
    states = [i["state"] for i in items]
    state = "done" if all(s == "done" for s in states) else "running" if "running" in states else \
        "blocked" if "blocked" in states else "todo" if "todo" in states else "waiting"
    open_items = [i for i in items if i["state"] != "done"]
    return {"key": key, "title": dict(STEPS)[key], "state": state, "done": states.count("done"), "total": len(items),
            "detail": "; ".join(f"{i['entry']}: {i['detail']}" for i in open_items[:2]), "items": items}


def result(run_dir: Path) -> dict:
    """Headline numbers of a finished run (projection.json, results.csv, selections.json)."""
    rep = json.loads((run_dir / "projection.json").read_text())
    rows = list(csv.DictReader(open(run_dir / "results.csv")))
    num = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "nan") else None
    focus = [r for r in rows if all(r[k] == v for k, v in FOCUS.items())]
    ks = sorted({int(float(r["k"])) for r in focus if r["algo"] == "facility"})
    kmid = ks[len(ks) // 2]
    table = []
    for r in focus:
        k = int(float(r["k"]))
        if (r["algo"].startswith("src_kmeans") and num(r, "clusters") == kmid) or (
                not r["algo"].startswith("src_kmeans") and (k == kmid or r["algo"] in ("handmade", "all_candidates"))):
            table.append({"algo": r["algo"], "k": k, "coverage_fit": num(r, "coverage_fit"),
                          "coverage_test": num(r, "coverage_test"), "words_used": num(r, "words_used_test"),
                          "nmi": num(r, "nmi"), "probe_acc": num(r, "probe_acc"), "probe_cv": num(r, "probe_cv"),
                          "stability": num(r, "stability")})
    sel = json.loads((run_dir / "selections.json").read_text())
    key = "/".join(FOCUS[k] for k in ("prompt", "cands", "y"))
    clusters = json.loads((run_dir / "clusters.json").read_text()).get(f"{key}/K10", [])
    best = rep["best_layer"]
    return {
        "best_layer": best, "n_layers": len(rep["layer_sweep"]), "n_fit_windows": rep.get("n_fit_windows"),
        "n_fit_groups": rep.get("n_fit_groups"), "classes": rep.get("classes", []), "chance": rep["chance"],
        "majority": rep.get("majority"), "n_probe": [rep.get("n_probe_train"), rep.get("n_probe_validation")],
        "layer_sweep": {L: v["val"]["top1"] for L, v in rep["layer_sweep"].items()},
        "maps": {k: {"heldout_r2": v["fit_heldout_dogs"]["r2"], "heldout_top1": v["fit_heldout_dogs"]["top1"],
                     "heldout_top10": v["fit_heldout_dogs"]["top10"], "test_top1": v["test_dataset"]["top1"],
                     "test_r2": v["test_dataset"]["r2"]} for k, v in rep["maps"].items()},
        "probe": {k: {"acc": v["acc"], "cv": v.get("cv_acc")} for k, v in rep["probe"].items()},
        "zero_shot": rep["zero_shot"], "source_clusters_nmi": {K: v["nmi_with_labels"] for K, v in
                                                               rep.get("source_clusters", {}).items()},
        "focus": FOCUS, "k": kmid, "table": table,
        "words_facility": sel.get(f"{key}/facility/{kmid}", [])[:40],
        "words_src_kmeans": [{"word": c["assigned_word"], "near": [w for w, _ in c["words"]], "n": c["n_fit"],
                              "top_label": c["top_label"], "share": c["top_label_share"]} for c in clusters]}


def run_status(r: dict, q) -> dict:
    datasets = [r["fit"]] if r["test"] == r["fit"] else [r["fit"], r["test"]]
    s1 = step("src", [audio_entry(d, r["window"], r["src"], q, r["manual_embedding"]) for d in datasets])
    s2 = step("dst", [audio_entry(d, r["window"], r["dst"], q, r["manual_embedding"]) for d in datasets])
    prompts = sorted(set(r["prompts"]) | {"sound"})
    s3 = step("vocab", [vocab_entry(v, p, r["dst"], q) for v in (r["vocab"], r["baseline_vocab"]) for p in prompts])
    run_dir = RUNS / r["name"]
    ready = all(s["state"] == "done" for s in (s1, s2, s3))
    jobs = [j for j in q if j[2] == r["job"]]
    logs = sorted((run_dir / "logs").glob(f"{r['job']}_*.log"), key=lambda p: p.stat().st_mtime) if run_dir.is_dir() else []
    res = None
    if (run_dir / "run.json").exists():
        item = {"entry": f"runs/{r['name']}", "state": "done", "detail": ""}
        try:
            res = result(run_dir)
        except Exception as e:  # a finished run whose files cannot be read is shown, not hidden
            item = {"entry": f"runs/{r['name']}", "state": "blocked", "detail": f"results unreadable: {type(e).__name__}: {e}"}
    elif jobs:
        last = logs[-1].read_text().strip().splitlines()[-1][:160] if logs and jobs[0][1] == "R" else ""
        item = {"entry": f"runs/{r['name']}", "state": "running", "detail": jobs_text(jobs) + (f": {last}" if last else "")}
    elif logs and ("Traceback" in logs[-1].read_text() or len(logs) >= 3):
        tail = [x for x in logs[-1].read_text().strip().splitlines() if x.strip()][-1][:200]
        item = {"entry": f"runs/{r['name']}", "state": "blocked", "detail": f"last job failed ({logs[-1].name}): {tail}"}
    elif ready:
        item = {"entry": f"runs/{r['name']}", "state": "todo", "detail": "inputs are in the store: ready to submit"}
    else:
        item = {"entry": f"runs/{r['name']}", "state": "waiting", "detail": "waits for steps 1-3"}
    steps = [s1, s2, s3, step("experiment", [item])]
    overall = "done" if steps[3]["state"] == "done" else "blocked" if any(s["state"] == "blocked" for s in steps) else \
        "running" if any(s["state"] == "running" for s in steps) else "todo"
    return {"run": r["name"], "job": r["job"], "inputs": {k: r[k] for k in (
        "fit", "test", "window", "rows", "src", "dst", "vocab", "baseline_vocab", "prompts", "animal", "fits")},
        "overall": overall, "percent": round(100 * sum(s["done"] / s["total"] for s in steps) / 4), "steps": steps,
        "result": res, "ready": ready, "log": str(logs[-1]) if logs else None}


def snapshot() -> dict:
    q = queue()
    runs = [run_status(r, q) for r in plan()]
    shared = {}
    for r in runs:
        for s in r["steps"][:3]:
            for i in s["items"]:
                shared.setdefault(i["entry"], {**i, "runs": 0})["runs"] += 1
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", str(REPO), "branch", "--show-current"], capture_output=True, text=True).stdout.strip()
    mine = [j for j in q if re.match(r"^(emb|fin|wds|dl|text_vocab|align_bridge|align_dog_bridge)", j[2])]
    return {"schema": 1, "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "host": socket.gethostname(), "user": getpass.getuser(), "checkout": {"branch": branch, "head": head, "path": str(REPO)},
            "steps": [{"key": k, "title": t} for k, t in STEPS],
            "summary": {"runs": len(runs), **{k: sum(r["overall"] == k for r in runs) for k in ("done", "running", "todo", "blocked")}},
            "runs": runs, "shared": sorted(shared.values(), key=lambda x: x["entry"]),
            "slurm": {"running": sum(j[1] == "R" for j in mine), "queued": sum(j[1] != "R" for j in mine)}}


def submit_embedding(ds: str, window: str, model: str, dry: bool) -> None:
    """One GPU job that embeds one dataset x window with one model (embed_wds.py), all layers."""
    python, mem = MODEL_ENV[model]
    name = emb_job(ds, window, model)
    for d in ("sbatch", "logs"):
        (SHARED / d).mkdir(parents=True, exist_ok=True)
    sizes = "|".join(f"GPU_MEM:{m}" for m in (16, 24, 48, 96) if m >= mem)
    script = SHARED / "sbatch" / f"{name}.sbatch"
    script.write_text(f"""#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=({sizes})&({GPU_GENS})
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --partition=NORMAL
#SBATCH --requeue
#SBATCH --output={SHARED}/logs/%x_%j.log
#SBATCH --error={SHARED}/logs/%x_%j.log
set -euo pipefail
umask 002
cd {REPO}
export PYTHONPATH={REPO}/src:{REPO}/pipeline/audio
export HF_HUB_CACHE=~/models/hf-hub HF_HUB_OFFLINE=1
echo "host $(hostname) gpu $(nvidia-smi -L 2>/dev/null | head -1) start $(date)"
{python} -s pipeline/audio/scripts/embed_wds.py {ds} --models {model} --windows {window} --no-catalog
echo "end $(date)"
""")
    if dry:
        print("would submit:", name)
        return
    out = subprocess.run(["sbatch", "--parsable", str(script)], capture_output=True, text=True, cwd=REPO)
    print(f"submitted {name}: job {out.stdout.strip()} {out.stderr.strip().splitlines()[-1] if out.returncode else ''}", flush=True)


def submit(snap: dict, dry: bool) -> int:
    by_name, n = {r["name"]: r for r in plan()}, 0
    for x in snap["shared"]:                 # embeddings first: a missing store entry that one GPU job can make
        if x["state"] == "todo" and x.get("submit"):
            submit_embedding(*x["submit"], dry)
            n += 1
    for s in snap["runs"]:
        if s["steps"][3]["state"] != "todo":
            continue
        r = by_name[s["run"]]
        (RUNS / r["name"] / "logs").mkdir(parents=True, exist_ok=True)
        log = RUNS / r["name"] / "logs" / "%x_%j.log"
        cmd = ["sbatch", "--parsable", f"--job-name={r['job']}", f"--output={log}", f"--error={log}",
               str(HERE.parent / "dog_bridge.sbatch"), "--name", r["name"], "--fit", r["fit"], "--test", r["test"],
               "--window", r["window"], "--rows", r["rows"], "--src", r["src"], "--dst", r["dst"], "--vocab", r["vocab"],
               "--baseline-vocab", r["baseline_vocab"], "--prompts", ",".join(r["prompts"]), "--animal", r["animal"]]
        if dry:
            print("would submit:", " ".join(cmd))
        else:
            out = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
            print(f"submitted {r['name']}: job {out.stdout.strip()} {out.stderr.strip().splitlines()[-1] if out.returncode else ''}", flush=True)
        n += 1
    return n


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.chmod(tmp, 0o664)
    os.replace(tmp, path)


def publish(snap: dict) -> None:
    PUBLISH.mkdir(parents=True, exist_ok=True)
    write_atomic(PUBLISH / "bridge.json", json.dumps(snap, indent=1))
    data = json.dumps(snap).replace("</", "<\\/")
    write_atomic(PUBLISH / "bridge.html", '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n<meta name="viewport" '
                 'content="width=device-width, initial-scale=1">\n' + PAGE.read_text().replace("/*__BRIDGE_JSON__*/null", data))
    # the map report page (data: bridge_map_report.py) and the sperm whale dashboard (data: whale_preview.py)
    for name in ("bridge_maps.html", "whale.html", "whale-demo.html", "dolphin.html"):
        page = PAGE.with_name(name)
        if page.is_file():
            write_atomic(PUBLISH / name, '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n<meta name="viewport" '
                         'content="width=device-width, initial-scale=1">\n' + page.read_text())
    print(f"published {len(snap['runs'])} runs to {PUBLISH}/bridge.json", file=sys.stderr, flush=True)


def show(snap: dict) -> None:
    for r in snap["runs"]:
        o = next((s for s in r["steps"] if s["state"] != "done"), None)
        print(f"{r['overall']:8s} {r['percent']:3d}%  {r['run']:45s} " + (f"{o['title']}: {o['state']} {o['detail'][:110]}" if o else "complete"))
    print(json.dumps(snap["summary"]), "slurm", json.dumps(snap["slurm"]))


def main(argv=None):
    os.umask(0o002)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["status", "submit", "publish", "watch"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--every", type=int, default=300)
    a = ap.parse_args(argv)
    if a.command == "watch":   # submit what became ready, publish, repeat until nothing is left to do
        while True:
            snap = snapshot()
            if submit(snap, False):
                snap = snapshot()
            publish(snap)
            if all(r["overall"] in ("done", "blocked") for r in snap["runs"]):
                print("watch: every run is done or blocked; stopping", flush=True)
                return
            time.sleep(a.every)
    snap = snapshot()
    if a.command == "submit":
        submit(snap, a.dry_run)
    elif a.command == "publish":
        publish(snap)
    show(snap)


if __name__ == "__main__":
    main()
