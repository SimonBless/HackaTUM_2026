#!/usr/bin/env python
"""fleet.py: one pipeline run = one YAML in fleet/configs/, one state folder in fleet/runs/<run>/.

    source fleet/scripts/env.sh                 # defines the `fleet` shortcut

    fleet run <run>                             # where the run stands and the exact next commands (the agent's loop)
    fleet take <run>                            # become the run's agent (prints `export HK_AGENT=...`)
    fleet log <run> "<what happened>" [--step align] [--jobs 2054001]
    fleet note <run> "<hand-over text>"         # appended to fleet/runs/<run>/NOTES.md
    fleet block <run> "<what only a person can fix>" [--needs <user>]
    fleet unblock <run> <id> [--note "..."]
    fleet claim <resource> --run <run>          # a shared job (an embedding several runs need); exit 3 = taken
    fleet unclaim <resource>
    fleet release <run> [--note "..."]          # stop being the run's agent

    fleet status                                # every run: steps, agent, blockers (the orchestrator's view)
    fleet publish                               # the same scan, written to the dashboard folder (fleet.json)
    fleet doctor                                # only the problems, each with its fix; exit 1 if one is serious
    fleet watch --every 600                     # status in a loop

`fleet run` reads the stores and Slurm to decide what is done (the stores are the truth, not the state file), writes
fleet/runs/<run>/state.json, the alignment config and any sbatch file the next step needs, and prints the commands.
It never submits, cancels or deletes anything: the agent does, and follows the job.

<run> is the config's file name without .yaml, or a path to the YAML. Config format: fleet/configs/README.md.
Needs the standard library and PyYAML (any hk-* env).
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

os.umask(0o002)  # AGENTS.md D5

REPO = Path(__file__).resolve().parents[2]
FLEET = Path(os.environ.get("HK_FLEET_DIR", REPO / "fleet"))  # configs/, runs/, state/ (override for tests)
CONFIGS, RUNS, SHARED = FLEET / "configs", FLEET / "runs", FLEET / "state"
BASE = Path(os.environ.get("HK_BASE", os.path.expanduser("~")))
WORK = Path(os.environ.get("HK_WORK", BASE / "embeddings"))
AUDIO_STORE = Path(os.environ.get("HK_EMB_STORE", WORK / "audio"))
TEXT_STORE = WORK / "text"
WEBDATASETS = Path(os.environ.get("HK_WEBDATASETS", Path(os.environ.get("HK_DATASETS", BASE / "datasets")) / "wbs"))
ALIGNMENTS = Path(os.environ.get("HK_ALIGNMENTS", BASE / "alignments"))
VALIDATION = Path(os.environ.get("HK_VALIDATION", WORK / "validation"))
COORD = Path(os.environ.get("HK_EMB_COORD", WORK / "coordination"))
HF_CACHE = Path(os.environ.get("HF_HUB_CACHE", BASE / "models" / "hf-hub"))
ENV_ROOT = Path(os.environ.get("HK_ENV_ROOT", os.path.expanduser("~/miniconda3/envs")))
PY_ALIGN = os.environ.get("HK_PY_ALIGN", sys.executable)
PY_TEXT = os.environ.get("HK_PY_TEXT", str(BASE / "miniconda3/envs/hk-text/bin/python"))
TEXT_REPO = Path(os.environ.get("HK_TEXT_REPO", BASE / "HackaTUM2026"))  # hk-text imports hackatum from here
PUBLISH = Path(os.environ.get("HK_FLEET_PUBLISH", BASE / "dashboard" / "fleet"))  # what the dashboard reads
FLEET_PAGE = REPO / "fleet" / "dashboard" / "index.html"
ME = getpass.getuser()

AUDIO_PLAN = REPO / "pipeline/audio/configs/embedding_plan.yaml"
BENCHMARKS = REPO / "pipeline/validation/benchmarks"
BOW = TEXT_REPO / "configs" / "bag_of_words"   # the lists the text job embeds: those of the checkout it runs from
A, V = "pipeline/alignment/scripts/align.py", "pipeline/validation/scripts"

AGENT_STALE_MIN = 30       # a run whose agent has not been heard from for this long is flagged
CLAIM_STALE_H = 6
LEFTOVER_H = 3             # a .partial / .tmp folder older than this with no Slurm job is a leftover
PART_WINDOWS = 50_000      # as in pipeline/audio/scripts/submit_plan.py: larger windows are embedded in parts
TEXT_PLAN_LISTS = ["words_20", "words_30", "words_40", "words_50", "words_100"]
CPU_TEXT_BACKENDS = {"static_vectors", "clap_text"}   # small enough for a CPU job (word vectors, CLAP text tower)
TEXT_GPUS = {"qwen3_8b_mean": 1, "llama_13b_mean": 1, "gemma3_27b_mean": 2, "qwen3_32b_mean": 2,
             "qwen3_embedding_8b_last": 1, "qwen3_embedding_8b_mean": 1}   # 48 GB cards; unknown models get 2
NAME = re.compile(r"^[a-z0-9]+(_[a-z0-9]+)*$")
SLUG = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")  # a Hugging Face repo id
DONE, RUNNING, TODO, WAITING, BLOCKED = "done", "running", "todo", "waiting", "blocked"
STEPS = ("audio", "text", "align", "validate")
TITLES = {"audio": "1 Embed training audio", "text": "2 Embed bag of words", "align": "3 Align 1 and 2",
          "validate": "4 Test on validation"}
TAKEN = 3                  # exit code: someone else holds it (as in validate.py)


# ------------------------------------------------------------------ small helpers
def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def age_min(stamp: str | None) -> float:
    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(stamp)).total_seconds() / 60
    except (TypeError, ValueError):
        return float("inf")


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.chmod(tmp, 0o664)
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=1) + "\n")


def append(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:  # one short line per write: appends from several agents do not interleave
        fh.write(line.rstrip("\n") + "\n")


def sh(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        return subprocess.CompletedProcess(cmd, 1, "", str(e))


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def safe(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.+-]", "~", name)
    return s if len(s) <= 180 else s[:160] + "~" + hashlib.sha1(name.encode()).hexdigest()[:12]


def slurm_users() -> list[str]:
    users = {ME}
    try:
        users |= set((yaml.safe_load((COORD / "assignments.yaml").read_text()) or {}).get("users") or {})
    except (OSError, yaml.YAMLError):
        pass
    return sorted(users)


def slurm_queue() -> list[dict]:
    out = sh(["squeue", "-h", "-u", ",".join(slurm_users()), "-o", "%u|%i|%j|%t"], 30).stdout
    return [dict(zip(("user", "id", "name", "state"), line.split("|"))) for line in out.splitlines()
            if line.count("|") == 3]


def queued(queue, *prefixes: str) -> list[dict]:
    return [j for j in queue if j["name"].startswith(prefixes)]


def jobs_text(jobs: list[dict]) -> str:
    return ", ".join(f"{j['id']} {j['name']} ({j['state']}, {j['user']})" for j in jobs[:4]) + \
        (f" and {len(jobs) - 4} more" if len(jobs) > 4 else "")


# ------------------------------------------------------------------ run configs
class ConfigError(ValueError):
    pass


def find_config(run: str) -> Path:
    p = Path(run)
    for cand in (p, CONFIGS / f"{run}.yaml", CONFIGS / run):
        if cand.is_file():
            return cand.resolve()
    hits = sorted(CONFIGS.rglob(f"{p.stem}.yaml"))
    if len(hits) == 1:
        return hits[0].resolve()
    raise SystemExit(f"no run config {run!r} in {rel(CONFIGS)}/ ({len(hits)} matches)")


def all_configs() -> list[Path]:
    """Every run config: *.yaml under fleet/configs/, except files and folders whose name starts with `_`."""
    return sorted(p for p in CONFIGS.rglob("*.yaml")
                  if not any(part.startswith("_") for part in p.relative_to(CONFIGS).parts))


def load_config(path: Path) -> dict:
    """Read and check a run config (fleet/configs/README.md). Returns it normalised."""
    raw = yaml.safe_load(path.read_text()) or {}
    unknown = set(raw) - {"audio", "text", "validation", "translation", "note"}
    if unknown or not {"audio", "text", "validation"} <= set(raw):
        raise ConfigError(f"{path.name}: needs audio, text, validation (optional note); unknown: {sorted(unknown)}")

    def side(d, unit_key):
        text = unit_key == "list"
        extra = set(d) - {"dataset", unit_key, "model", "layer"} - ({"pooling"} if text else set())
        if extra or not {"dataset", unit_key, "model"} <= set(d):
            raise ConfigError(f"{path.name}: a side needs dataset, {unit_key}, model (optional layer"
                              f"{', pooling' if text else ''}); got {sorted(d)}")
        datasets = d["dataset"] if isinstance(d["dataset"], list) else [d["dataset"]]
        for n in [*datasets, d[unit_key]] + ([] if text else [d["model"]]):
            if not NAME.match(str(n)):
                raise ConfigError(f"{path.name}: {n!r} is not lowercase letters/digits joined by single underscores")
        if text and not (NAME.match(str(d["model"])) or SLUG.match(str(d["model"]))):
            raise ConfigError(f"{path.name}: text model {d['model']!r} is neither a store name nor a Hugging Face "
                              "repo id (org/name)")
        out = {"datasets": sorted(datasets), "unit": d[unit_key], "model": d["model"], "layer": d.get("layer", "default")}
        if text:  # `spec` is what the YAML says; `model` becomes the store folder name once the text stage resolved it
            out.update(spec=d["model"], pooling=d.get("pooling"))
        return out

    val = raw["validation"]
    val = [val] if isinstance(val, str) else list(val or [])
    if raw["validation"] is None:  # a missing value is a mistake; a training-only run says `validation: []`
        raise ConfigError(f"{path.name}: validation lists no benchmark (write `validation: []` for a run that only trains)")
    tr = raw.get("translation") or []   # benchmarks whose recordings are translated into words and judged by an LLM
    tr = [tr] if isinstance(tr, (str, dict)) else list(tr)
    tr = [{"benchmark": t} if isinstance(t, str) else dict(t) for t in tr]
    for t in tr:
        if set(t) - {"benchmark", "subject", "judge_model"} or not NAME.match(str(t.get("benchmark", ""))):
            raise ConfigError(f"{path.name}: a translation entry is a benchmark name or {{benchmark, subject, judge_model}}")
    return {"run": path.stem, "config": rel(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "audio": side(raw["audio"], "window"), "text": side(raw["text"], "list"), "validation": val,
            "translation": tr,
            "note": raw.get("note", "")}


# ------------------------------------------------------------------ step 1 (and validation audio): audio embeddings
def plan_model(model: str) -> dict | None:
    plan = yaml.safe_load(AUDIO_PLAN.read_text())
    return next((m for m in plan["models"] if m["name"] == model), None)


def audio_entry(ds: str, w: str, model: str, queue) -> tuple[str, str]:
    unit = AUDIO_STORE / ds / w
    if (unit / model / "meta.json").exists():
        return DONE, ""
    jobs = queued(queue, f"emb_{ds}_{model}", f"emb_{ds}_{w}_{model}", f"fin_{ds}_{w}_{model}")
    if jobs:
        return RUNNING, jobs_text(jobs)
    marks = [p for p in (unit / f"{model}.partial", unit / f"{model}.parts") if p.exists()]
    if marks and time.time() - max(p.stat().st_mtime for p in marks) < LEFTOVER_H * 3600:
        parts = len(list((unit / f"{model}.parts").glob("part_*/done.json")))
        return RUNNING, f"{marks[0].name} is being written, no job of ours in the queue" + (f"; {parts} parts done" if parts else "")
    return TODO, ("leftover " + marks[0].name + " (no job writes it; the next job replaces it)") if marks else ""


def audio_step(run_dir: Path, pairs: list[tuple[str, str]], model: str, queue, why: str) -> dict:
    """State of the (dataset, window) entries of one audio model, and how to get the missing ones made."""
    items, actions, state = [], [], DONE
    m = plan_model(model)
    todo: dict[str, list[str]] = {}
    for ds, w in pairs:
        st, detail = audio_entry(ds, w, model, queue)
        if st == TODO:
            if not (WEBDATASETS / ds / "info.json").exists():
                st, detail = BLOCKED, f"no webdataset {WEBDATASETS / ds} (data stage: build_webdataset.py)"
            elif m is None:
                st, detail = BLOCKED, f"audio model {model!r} is not in {rel(AUDIO_PLAN)} (no encoder wrapper / env)"
            else:
                todo.setdefault(ds, []).append(w)
        items.append({"entry": f"audio/{ds}/{w}/{model}", "state": st, "detail": detail})
    for ds, windows in todo.items():
        sizes = {w: (read_json(AUDIO_STORE / ds / w / "window.json") or {}).get("n_windows") for w in windows}
        claim = f"audio/{ds}/{model}"
        for it in items:  # say how each missing entry gets made
            w = it["entry"].split("/")[2]
            if it["state"] == TODO and it["entry"].startswith(f"audio/{ds}/") and not it["detail"]:
                n = sizes.get(w)
                it["detail"] = ("window table missing" if n is None else
                                f"{n:,} recordings/windows: too large for one job, an audio feeder has to embed it in parts"
                                if n > PART_WINDOWS else f"{n:,} recordings/windows: one GPU job, under an hour")
        if any(n is None for n in sizes.values()):
            missing = [w for w, n in sizes.items() if n is None]
            actions.append({"what": f"make the window table(s) {missing} of {ds} first (seconds to minutes, workstation)",
                            "commands": [f"PYTHONPATH=src:pipeline/audio $HK_PY_AUDIO -s -P -c \"from audio_pipeline import "
                                         f"emb_store as es; [es.make_windows('{ds}', w) for w in {missing}]\"",
                                         "fleet run " + run_dir.name]})
        elif any(n > PART_WINDOWS for n in sizes.values()):
            big = {w: n for w, n in sizes.items() if n > PART_WINDOWS}
            actions.append({
                "what": f"{ds} x {model} {big}: too large for one job. Only the audio feeder embeds it (in parts)",
                "commands": [f"tail -8 {COORD}/NOTES.md; cat {COORD}/assignments.yaml     # whose scope is {ds} x {model}?",
                             f"# yours: PYTHONPATH=src:pipeline/audio $HK_PY_AUDIO -s -P pipeline/audio/scripts/submit_plan.py "
                             f"--run {time.strftime('%Y-%m-%d')}_embed-grid --datasets {ds} --models {model}",
                             f"# another user's: add one line to {COORD}/NOTES.md asking for it, then wait (fleet run shows "
                             "it as running once their feeder queued it)"]})
        else:
            f = write_audio_sbatch(run_dir, ds, model, windows, m)
            actions.append({"what": f"embed {ds} x {model}, windows {windows} ({why}); 1 GPU job, under an hour",
                            "commands": [f"fleet claim {claim} --run {run_dir.name}     # exit 3: another run is on it, wait",
                                         f"sbatch --test-only {rel(f)} && sbatch --parsable {rel(f)}",
                                         f"fleet log {run_dir.name} 'submitted emb_{ds}_{model}' --step audio --jobs <id>",
                                         f"# when it finished: fleet unclaim {claim}"]})
    states = {i["state"] for i in items}
    for s in (BLOCKED, TODO, RUNNING):
        if s in states:
            state = s
            break
    return {"state": state, "items": items, "actions": actions,
            "detail": next((i["detail"] for i in items if i["state"] != DONE and i["detail"]), ""),
            "progress": [sum(i["state"] == DONE for i in items), len(items)]}


def write_audio_sbatch(run_dir: Path, ds: str, model: str, windows: list[str], m: dict) -> Path:
    env = Path(m["env"])
    py = (env if env.is_absolute() else ENV_ROOT / env) / "bin" / "python"
    mem = m.get("gpu_mem")
    constraint = ("|".join(f"GPU_MEM:{x}" for x in (16, 24, 48, 96) if x >= int(mem)) if mem else
                  "GPU_GEN:TURING|GPU_GEN:AMPERE|GPU_GEN:ADA|GPU_GEN:HOPPER|GPU_GEN:BLACKWELL")
    extra = f"{m['extra_path']}:" if m.get("extra_path") else ""
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    f = run_dir / "sbatch" / f"emb_{ds}_{model}.sbatch"
    # the job name is the audio feeder's (emb_<dataset>_<model>), so no feeder submits the same run next to it
    write_atomic(f, f"""#!/bin/bash
#SBATCH --job-name=emb_{ds}_{model}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint={constraint}
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --partition=NORMAL
#SBATCH --requeue
#SBATCH --output={run_dir}/logs/%x_%j.log
#SBATCH --error={run_dir}/logs/%x_%j.log
# written by fleet.py for run {run_dir.name}; same job as pipeline/audio/scripts/submit_plan.py would submit
set -euo pipefail
source {REPO}/fleet/scripts/env.sh
cd {REPO}
export PYTHONPATH={extra}{REPO}/src:{REPO}/pipeline/audio
echo "host $(hostname) gpu $(nvidia-smi -L 2>/dev/null | head -1) start $(date)"
{py} -s pipeline/audio/scripts/embed_wds.py {ds} --models {model} --windows {' '.join(windows)} --no-catalog
echo "end $(date)"
""")
    return f


# ------------------------------------------------------------------ step 2: text embeddings of the bag of words
TEXT_SCRIPT = TEXT_REPO / "pipeline/preprocessing/scripts/embed_text_layers.py"   # the checkout the job runs from
TEXT_TOOL = TEXT_REPO / "pipeline/preprocessing/scripts/text_model.py"            # the general text stage, if merged
_DESCRIBED: dict = {}


def text_describe(spec: str, pooling: str | None) -> dict:
    """What the text stage (in the checkout its jobs run from) says about a text model: store folder name, backend,
    whether the weights are cached, or why it cannot be used. `spec` is a store name or a Hugging Face repo id."""
    key = (spec, pooling)
    if key in _DESCRIBED:
        return _DESCRIBED[key]
    if TEXT_TOOL.is_file():  # general text stage: any repo id works
        res = sh([sys.executable, str(TEXT_TOOL), "describe", spec, *(["--pooling", pooling] if pooling else [])], 120)
        try:  # one model: an object; several: a list
            data = json.loads(res.stdout)
            info = dict(data[0] if isinstance(data, list) else data)
        except (ValueError, IndexError, TypeError, KeyError):
            info = {"store_name": None, "error": (res.stderr.strip() or res.stdout.strip() or "no answer")[-300:]}
        info["general"] = True
    else:                    # the older text stage: only the names hard-coded in its script
        known, datasets = text_stage_spec()
        if spec in known:
            info = {"store_name": spec, "backend": "hf_causal_lm", "cached": True, "error": None, "datasets": datasets}
        else:
            info = {"store_name": spec if NAME.match(spec) else None, "datasets": datasets, "error": (
                f"the text stage in {TEXT_REPO} only knows {', '.join(sorted(known))}. {spec!r} needs the general text "
                "stage (text_model.py, branch text/any-hf-model) merged into main and pulled there")}
        info["general"] = False
    _DESCRIBED[key] = info
    return info


def text_stage_spec() -> tuple[set[str], set[str]]:
    """(text models, datasets) the text stage can embed: the keys of MODELS_SPEC and DATASETS in its script."""
    import ast

    found: dict[str, set[str]] = {}
    for node in ast.parse(TEXT_SCRIPT.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            for t in node.targets:
                if getattr(t, "id", None) in ("MODELS_SPEC", "DATASETS"):
                    found[t.id] = {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
    return found.get("MODELS_SPEC", set()), found.get("DATASETS", set())


def text_step(run_dir: Path, cfg: dict, queue) -> dict:
    t = cfg["text"]
    info = text_describe(t["spec"], t.get("pooling"))
    model, lst = info.get("store_name") or t["spec"], t["unit"]
    t["model"] = model   # the store folder name, used by the alignment config and the validation step
    items, state, actions = [], DONE, []
    for ds in t["datasets"]:
        unit = TEXT_STORE / ds / lst
        if (unit / model / "meta.json").exists():
            st, detail = DONE, ""
        elif not (BOW / ds / f"{lst}.yaml").exists():
            st, detail = BLOCKED, f"no bag of words {rel(BOW / ds / (lst + '.yaml'))}: the data stage has to write it"
        elif info.get("error"):
            st, detail = BLOCKED, info["error"]
        elif not info["general"] and ds not in info.get("datasets", ()):
            st, detail = BLOCKED, f"dataset {ds!r} is not in DATASETS of {TEXT_SCRIPT} (older text stage)"
        else:
            jobs = queued(queue, f"text_{model}")
            tmp = list(unit.glob(f".{model}.tmp-*")) if unit.exists() else []
            if jobs:
                st, detail = RUNNING, jobs_text(jobs)
            elif tmp and time.time() - max(p.stat().st_mtime for p in tmp) < LEFTOVER_H * 3600:
                st, detail = RUNNING, f"{tmp[0].name} is being written"
            elif not os.access(TEXT_STORE, os.W_OK):
                st, detail = BLOCKED, (f"the text store {TEXT_STORE} is read-only for {ME}: its owner makes it "
                                       "group-writable (chmod -R g+w) or runs this step")
            else:
                st, detail = TODO, ("delete leftover " + str(tmp[0]) + " first") if tmp else ""
        items.append({"entry": f"text/{ds}/{lst}/{model}", "state": st, "detail": detail})
    states = {i["state"] for i in items}
    for s in (BLOCKED, TODO, RUNNING):
        if s in states:
            state = s
            break
    if state == TODO:
        static = info.get("backend") in CPU_TEXT_BACKENDS
        f = write_text_sbatch(run_dir, model, t["spec"], t.get("pooling"), lst, 0 if static else TEXT_GPUS.get(model, 2))
        if os.environ.get("HK_TEXT_REPO"):  # a checkout other than the env's install, set in fleet/env.local.sh
            cmds = [f"git -C {TEXT_REPO} diff $(git -C {TEXT_REPO} merge-base HEAD origin/main) > {rel(run_dir)}/text_stage.patch; "
                    f"git -C {TEXT_REPO} log --oneline -1; wc -l {rel(run_dir)}/text_stage.patch     # the text code this run "
                    "uses is this checkout WITH its uncommitted changes (on purpose, fleet/env.local.sh): keep the patch "
                    "in the run folder as the record of it"]
        else:
            cmds = [f"git -C {TEXT_REPO} status --short -- src slurm pipeline/preprocessing configs; "
                    f"git -C {TEXT_REPO} log --oneline -1     # must be clean, on main"]
        cmds.append(f"fleet claim text/{model} --run {run_dir.name}     # exit 3: another run is on it, wait")
        if info.get("cached") is False:
            cmds.append(f"(cd {TEXT_REPO} && HF_HUB_OFFLINE=0 $HK_PY_TEXT -I pipeline/preprocessing/scripts/text_model.py "
                        f"download {t['spec']})     # once, on a workstation: weights of {info.get('repo')} into the shared "
                        "HF cache (AGENTS.md D1); add the line it prints to models/MANIFEST.<user>.md")
        cmds += [f"sbatch --test-only {rel(f)} && sbatch --parsable {rel(f)}",
                 f"fleet log {run_dir.name} 'submitted text_{model}' --step text --jobs <id>",
                 f"# when it finished: fleet unclaim text/{model}"]
        actions.append({
            "what": (f"embed the bags of words with {model}" + (f" ({info['repo']})" if info.get("repo") else "") + ": one "
                     + ("CPU job (a small model, no GPU)" if static else "job that loads the model once")
                     + " and embeds every dataset's lists (finished ones are skipped), so it serves all runs with this "
                     "text model" + ("; weights are not in the shared cache yet: download first" if info.get("cached") is False else "")),
            "commands": cmds})
    return {"state": state, "items": items, "actions": actions,
            "detail": next((i["detail"] for i in items if i["state"] != DONE and i["detail"]), ""),
            "progress": [sum(i["state"] == DONE for i in items), len(items)]}


def write_text_sbatch(run_dir: Path, model: str, spec: str, pooling: str | None, lst: str, gpus: int) -> Path:
    lists = ",".join(dict.fromkeys([*TEXT_PLAN_LISTS, lst]))
    gres = (f"#SBATCH --gres=gpu:{gpus}\n#SBATCH --constraint=GPU_MEM:48&GPU_GEN:AMPERE\n#SBATCH --cpus-per-task=8\n"
            "#SBATCH --mem=96G") if gpus else "#SBATCH --gres=gpu:0\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=16G"
    args = f"--models {spec}" + (f" --pooling {pooling}" if pooling else "") + ("" if gpus else " --device cpu")
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    f = run_dir / "sbatch" / f"text_{model}.sbatch"
    write_atomic(f, f"""#!/bin/bash
#SBATCH --job-name=text_{model}
#SBATCH --nodes=1
#SBATCH --ntasks=1
{gres}
#SBATCH --time=01:00:00
#SBATCH --partition=NORMAL
#SBATCH --output={run_dir}/logs/%x_%j.log
#SBATCH --error={run_dir}/logs/%x_%j.log
# written by fleet.py for run {run_dir.name}. The text-stage code is the one in {TEXT_REPO}
# (PYTHONPATH, so it does not matter which checkout the hk-text env has installed).
# Over an hour for this model? Resubmit with --partition=DEADLINE --comment="Collaboration results" (AGENTS.md D2).
set -euo pipefail
source {REPO}/fleet/scripts/env.sh
cd {TEXT_REPO}
export PYTHONPATH={TEXT_REPO}/src TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=$(dirname "$(dirname "$HK_PY_TEXT")")/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}   # the env's libstdc++ first
echo "job ${{SLURM_JOB_ID:-local}} on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | paste -sd ';' || echo no GPU)"
"$HK_PY_TEXT" -s -P pipeline/preprocessing/scripts/embed_text_layers.py {args} --datasets all --lists {lists}
echo "end $(date)"
""")
    return f


# ------------------------------------------------------------------ step 3: alignment
def write_align_config(run_dir: Path, cfg: dict) -> Path:
    a, t = cfg["audio"], cfg["text"]
    doc = {"a": {"modality": "audio", "model": a["model"], "layer": a["layer"],
                 "sources": [{"dataset": d, "unit": a["unit"]} for d in a["datasets"]]},
           "b": {"modality": "text", "model": t["model"], "layer": t["layer"],
                 "sources": [{"dataset": d, "unit": t["unit"]} for d in t["datasets"]]}}
    f = run_dir / "align.yaml"
    text = (f"# Alignment config of fleet run {cfg['run']}; generated from {cfg['config']} by fleet.py, do not edit.\n"
            + yaml.safe_dump(doc, sort_keys=False))
    if not f.exists() or f.read_text() != text:
        write_atomic(f, text)
    return f


def align_step(run_dir: Path, cfg: dict, queue, inputs_done: bool) -> dict:
    f = run_dir / "align.yaml"
    if NAME.match(str(cfg["text"]["model"])):
        write_align_config(run_dir, cfg)
    if not inputs_done:
        return {"state": WAITING, "detail": "needs the audio and text embeddings of steps 1 and 2", "items": [],
                "actions": [], "name": None, "progress": [0, 5]}
    res = sh([PY_ALIGN, "-I", str(REPO / A), str(f), "--dry-run"], 600)
    name, seeds, mismatch, lines = None, {}, [], res.stdout.splitlines()
    for line in lines:
        if line.startswith("name "):
            name = line.split(None, 1)[1].strip()
        m = re.match(r"seed\s+(\d+):\s*(.*)", line)
        if m:
            seeds[m[1]] = m[2].strip()
        if "MISMATCH" in line:
            mismatch.append(line.strip())
    if not name:
        tail = (res.stderr.strip() or res.stdout.strip()).splitlines()
        return {"state": BLOCKED, "detail": "align.py --dry-run failed: " + (tail[-1][:300] if tail else "no output"),
                "items": [], "actions": [{"what": "read the dry-run error", "commands": [f"$HK_PY_ALIGN -I {A} {rel(f)} --dry-run"]}],
                "name": None, "progress": [0, 5]}
    finished = [s for s, v in seeds.items() if v.startswith("finished")]
    jobs = queued(queue, f"align_{name[:40]}")
    info = [ln.strip() for ln in lines if ln.startswith(("clusters", "matching", "WARNING", "memory"))]
    out = {"name": name, "seeds": seeds, "items": [{"entry": f"alignments/{name}", "state": "", "detail":
           f"{len(finished)}/{len(seeds)} seeds finished"}], "actions": [], "info": info,
           "progress": [len(finished), len(seeds) or 5]}
    if mismatch:
        return {**out, "state": BLOCKED, "detail": "finished seeds were fitted from other inputs: " + "; ".join(mismatch)
                + ". Do not --overwrite on your own: fleet block"}
    if seeds and len(finished) == len(seeds):
        if not (ALIGNMENTS / name / "projection.json").exists():
            return {**out, "state": TODO, "detail": "all seeds finished, projection.json missing", "actions": [
                {"what": "write projection.json (seconds, no fitting)", "commands": [f"$HK_PY_ALIGN -I {A} {rel(f)}"]}]}
        return {**out, "state": DONE, "detail": f"{len(seeds)} seeds"}
    if jobs:
        return {**out, "state": RUNNING, "detail": f"{len(finished)}/{len(seeds)} seeds finished; " + jobs_text(jobs)}
    return {**out, "state": TODO, "detail": f"{len(finished)}/{len(seeds)} seeds finished", "actions": [{
        "what": "fit the unfinished seeds (CPU array job, one task per seed). The dry-run's matching time is PER SEED "
                "on 1 worker; --workers 4 divides it by about 4 (same result, 16 CPUs per task). Still over ~45 min per "
                "seed after that -> add --partition DEADLINE --time <hh:mm:ss> (alignment AGENTS.md A2)",
        "commands": [f"$HK_PY_ALIGN -I {A} {rel(f)} --dry-run",
                     f"$HK_PY_ALIGN -I {A} {rel(f)} --submit --python $HK_PY_ALIGN --workers 4 --test-only",
                     f"$HK_PY_ALIGN -I {A} {rel(f)} --submit --python $HK_PY_ALIGN --workers 4",
                     f"fleet log {run_dir.name} 'submitted align array' --step align --jobs <id>"]}]}


# ------------------------------------------------------------------ step 4: validation, step 5: the run's result
def validate_step(run_dir: Path, cfg: dict, queue, align: dict) -> dict:
    name, items, actions = align.get("name"), [], []
    tr = cfg["translation"]
    total = len(cfg["validation"]) + len(tr)
    if not total:  # a training-only run: steps 1-3, the stored projection is the result
        return {"state": DONE, "items": [], "actions": [], "progress": [1, 1],
                "detail": "not requested: this run only trains (validation: [] in its YAML)"}
    have = [b for b in cfg["validation"] if (BENCHMARKS / f"{b}.yaml").is_file()]
    bench_dataset = lambda b: yaml.safe_load((BENCHMARKS / f"{b}.yaml").read_text())["dataset"]  # noqa: E731
    if align["state"] != DONE or not name:
        # the projection is not there yet, but the benchmarks' own audio does not depend on it: get it embedded now
        pairs = sorted({(bench_dataset(b), w) for b in have for w in ("whole", cfg["audio"]["unit"])}
                       | {(bench_dataset(t["benchmark"]), cfg["audio"]["unit"]) for t in tr
                          if (BENCHMARKS / f"{t['benchmark']}.yaml").is_file()})
        sub = audio_step(run_dir, pairs, cfg["audio"]["model"], queue, "benchmark audio") if pairs else \
            {"state": DONE, "items": [], "actions": []}
        state = TODO if sub["actions"] else RUNNING if sub["state"] == RUNNING else WAITING
        return {"state": state, "detail": "scoring needs the stored alignment of step 3; the benchmarks' audio "
                "(embedded with this run's audio model) can be made meanwhile",
                "items": [{**i, "entry": "needs " + i["entry"]} for i in sub["items"]], "actions": sub["actions"],
                "progress": [0, total]}
    cells = {}
    if have:
        res = sh([PY_ALIGN, "-I", str(REPO / V / "status.py"), "--json", "--projections", name, "--benchmarks", *have], 900)
        cells = {c["benchmark"]: c for c in json.loads(res.stdout)} if res.stdout.strip().startswith("[") else {}
    for b in cfg["validation"]:
        if b not in have:
            items.append({"entry": f"benchmark {b}", "state": WAITING,
                          "detail": f"{rel(BENCHMARKS / (b + '.yaml'))} does not exist yet (being implemented)"})
            continue
        c = cells.get(b)
        if c is None:
            items.append({"entry": f"benchmark {b}", "state": BLOCKED, "detail": "validation status.py gave no answer"})
            continue
        vstate, detail = c["state"], c.get("detail", "")
        st = {"done": DONE, "claimed": RUNNING, "embedding": RUNNING, "unsupported": BLOCKED}.get(vstate, TODO)
        if vstate == "claimed" and os.environ.get("HK_AGENT") and os.environ["HK_AGENT"] in detail:
            st = TODO  # our own claim: carry on
        items.append({"entry": f"benchmark {b}", "state": st, "detail": f"{vstate}" + (f": {detail}" if detail else "")})
        if st != TODO:
            continue
        cmds = [f"$HK_PY_ALIGN -I {V}/validate.py --projection {name} --benchmark {b} --claim     # exit 3: taken, wait",
                f"$HK_PY_ALIGN -I {V}/validate.py --projection {name} --benchmark {b} --check     # exit 0: ready to score"]
        # the benchmark's own audio, embedded with the projection's audio model (whole + the fit window)
        bench = yaml.safe_load((BENCHMARKS / f"{b}.yaml").read_text())
        pairs = sorted({(bench["dataset"], w) for w in ("whole", cfg["audio"]["unit"])})
        sub = audio_step(run_dir, pairs, cfg["audio"]["model"], queue, f"benchmark {b}")
        classes = VALIDATION / "_classes" / b / cfg["text"]["model"] / "meta.json"
        if sub["state"] in (TODO, BLOCKED, RUNNING):
            for i in sub["items"]:
                if i["state"] != DONE:
                    items.append({"entry": "  needs " + i["entry"], "state": i["state"], "detail": i["detail"]})
            actions += sub["actions"]
        if not classes.exists() and not queued(queue, "val_embed_classes"):
            tinfo = text_describe(cfg["text"]["spec"], cfg["text"].get("pooling"))
            lib = 'LD_LIBRARY_PATH=$(dirname "$(dirname "$HK_PY_TEXT")")/lib'
            if tinfo.get("backend") in CPU_TEXT_BACKENDS:
                cmds += [f"PYTHONPATH={TEXT_REPO}/src {lib} $HK_PY_TEXT -s -P {V}/embed_classes.py --projection {name} "
                         f"--benchmark {b} --device cpu     # class names missing: a small text model, seconds on CPU"]
            else:
                cmds += [f"mkdir -p pipeline/validation/runs/logs && sbatch {V}/embed_classes.sbatch {name} {b}"
                         "     # class names missing: 1 GPU, minutes (or on a free workstation GPU: "
                         f"PYTHONPATH={TEXT_REPO}/src {lib} $HK_PY_TEXT -s -P {V}/embed_classes.py --projection {name} "
                         f"--benchmark {b})"]
        cmds += [f"$HK_PY_ALIGN -I {V}/validate.py --projection {name} --benchmark {b}     # score; releases the claim",
                 f"fleet log {run_dir.name} '<top-1, chance, random maps of {b}>' --step validate"]
        actions.append({"what": f"score {name} on {b} (pipeline/validation/AGENTS.md V1). The benchmark's data and class "
                                "names need not match the fit: that is the test", "commands": cmds})
    window = cfg["audio"]["unit"]
    for t in tr:   # validation by translation (pipeline/validation/AGENTS.md V2): translate, then an LLM judges
        b = t["benchmark"]
        entry = f"translation {b} ({window} windows)"
        if not (BENCHMARKS / f"{b}.yaml").is_file():
            items.append({"entry": entry, "state": WAITING, "detail": f"{rel(BENCHMARKS / (b + '.yaml'))} does not exist yet"})
            continue
        out = VALIDATION / name / "_translation" / f"{b}.{window}"
        common = f"--projection {name} --benchmark {b}"
        if (out / "judge_summary.json").is_file():
            items.append({"entry": entry, "state": DONE, "detail": "translated and judged"})
        elif not (out / "translation.json").is_file():
            sub = audio_step(run_dir, [(bench_dataset(b), window)], cfg["audio"]["model"], queue, f"translation {b}")
            if sub["state"] != DONE:
                items.append({"entry": entry, "state": sub["state"], "detail": "needs the benchmark's audio in the fit window"})
                items += [{"entry": "  needs " + i["entry"], "state": i["state"], "detail": i["detail"]}
                          for i in sub["items"] if i["state"] != DONE]
                actions += sub["actions"]
            else:
                items.append({"entry": entry, "state": TODO, "detail": "not translated yet"})
                actions.append({"what": f"translate the recordings of {b} into words with every seed and with random "
                                        "maps (CPU, seconds; no label is used)",
                                "commands": [f"$HK_PY_ALIGN -I {V}/translate.py {common} --window {window}",
                                             f"fleet log {run_dir.name} '<how many distinct words and sentences>' --step validate"]})
        else:
            subject = t.get("subject") or "<what was recorded, without the label>"
            model = f" --model {t['judge_model']}" if t.get("judge_model") else ""
            judge = f"$HK_PY_ALIGN -I {V}/judge_translation.py {common} --window {window} --subject \"{subject}\"{model}"
            key_file = Path(os.environ.get("HK_OPENAI_KEY_FILE", Path.home() / ".config/hackatum/openai_key"))
            if not t.get("subject"):
                items.append({"entry": entry, "state": BLOCKED, "detail": "translated; the run's YAML gives no `subject` "
                              "for the judge (what was recorded, without the label)"})
            elif not (os.environ.get("OPENAI_API_KEY") or key_file.is_file()):
                items.append({"entry": entry, "state": BLOCKED, "detail": f"translated; judging needs the OpenAI key of "
                              f"the fleet's owner in {key_file} (chmod 600) or $OPENAI_API_KEY. Check the prompts "
                              f"meanwhile: {judge} --dry-run"})
            else:
                items.append({"entry": entry, "state": TODO, "detail": "translated, not judged yet"})
                actions.append({"what": f"let the LLM judge the translations of {b} (workstation, internet; sends the "
                                        "translated words and the class names to OpenAI, nothing else; calls are cached)",
                                "commands": [judge + " --dry-run     # the prompts and the number of calls", judge,
                                             f"fleet log {run_dir.name} '<margin and top-1 of seeds vs controls>' --step validate"]})
    states = {i["state"] for i in items if not i["entry"].startswith("  ")}
    state = next((s for s in (TODO, RUNNING, BLOCKED, WAITING) if s in states), DONE)
    n_done = sum(i["state"] == DONE for i in items if i["entry"].startswith(("benchmark ", "translation ")))
    return {"state": state, "items": items, "actions": actions, "progress": [n_done, total],
            "detail": f"{n_done}/{total} " + ("benchmarks scored" if not tr else "tests done")}


def write_result(run_dir: Path, cfg: dict, name: str) -> list[dict]:
    """The run's own result files, written from the validation summaries (nothing for the agent to run)."""
    rows = []
    for b in cfg["validation"]:
        s = read_json(VALIDATION / name / b / "summary.json") or {}
        for mode, m in (s.get("modes") or {}).items():
            rows.append({"benchmark": b, "mode": mode, "seeds": len(s.get("seeds", [])), "top1": m["top1"]["mean"],
                         "top1_std": m["top1"]["std"], "top5": m["top5"]["mean"], "top5_std": m["top5"]["std"],
                         "chance_top1": m["chance_top1"], "chance_top5": m["chance_top5"],
                         "control_top1": m.get("control_top1"), "control_top1_std": m.get("control_top1_std"),
                         "n_scored": m["n_scored"], "n_classes": m["n_classes"], "in_fit_share": m.get("in_fit_share")})
    write_json(run_dir / "result.json", {"run": cfg["run"], "projection": name, "rows": rows})
    if not cfg["validation"] and not cfg["translation"]:
        seeds = sorted(d.name[5:] for d in (ALIGNMENTS / name).glob("seed_*") if (d / "transform.npz").is_file())
        text = "\n".join([f"# Result of run `{cfg['run']}`", "", "Generated by `fleet run`; do not edit.", "",
                          "Training only: the run's YAML lists no validation benchmark, so nothing was scored. "
                          "The result is the stored projection.", "", f"Projection: `{name}`", "",
                          f"- folder: `{ALIGNMENTS / name}` (`projection.json`, one `seed_<seed>/transform.npz` per seed)",
                          f"- seeds: {len(seeds)} ({', '.join(seeds)})",
                          "- apply it: `pipeline/alignment/README.md`, \"Applying a stored alignment\"", ""])
        if not (run_dir / "RESULT.md").exists() or (run_dir / "RESULT.md").read_text() != text:
            write_atomic(run_dir / "RESULT.md", text)
        return rows

    def pm(mean, std):
        return f"{mean:.3f}" + (f" ± {std:.3f}" if std is not None else "")

    lines = [f"# Result of run `{cfg['run']}`", "", "Generated by `fleet run` from the validation summaries; do not edit.", "",
             f"Projection: `{name}`", "",
             "| Benchmark | Mode | Top-1 | Chance | Random maps top-1 | Top-5 | Chance | Scored | Classes | In fit | Seeds |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        control = pm(r["control_top1"], r["control_top1_std"]) if r["control_top1"] is not None else "–"
        infit = f"{r['in_fit_share']:.0%}" if r["in_fit_share"] is not None else "–"
        lines.append(f"| `{r['benchmark']}` | {r['mode']} | {pm(r['top1'], r['top1_std'])} | {r['chance_top1']:.3f} | "
                     f"{control} | {pm(r['top5'], r['top5_std'])} | {r['chance_top5']:.3f} | {r['n_scored']} | "
                     f"{r['n_classes']} | {infit} | {r['seeds']} |")
    lines += ["", "\"In fit\" is the share of the scored recordings that were part of the projection's training audio "
                  "(no labels enter the fit either way). 0 % is the out-of-distribution test validation was built for; "
                  "100 % means the benchmark was scored on the training recordings themselves, an in-distribution test.",
              "A top-1 inside the range of \"Random maps\" is no better than a random map of the same shape."]
    if not rows:
        lines = lines[:6]   # no embedding-space benchmark in this run: drop the empty table and its footnote
    for t in cfg["translation"]:
        js = read_json(VALIDATION / name / "_translation" / f"{t['benchmark']}.{cfg['audio']['unit']}" / "judge_summary.json")
        if not js:
            continue
        c = len(js["classes"])
        lines += ["", f"## Translation of `{t['benchmark']}`, judged by {js['judge']['model']}", "",
                  f"Every {cfg['audio']['unit']} window of a recording becomes its nearest word; the judge rates from 0 to 10 "
                  f"how close the sentence is to each of the {c} classes, without seeing the label. Classes weigh the same.", "",
                  "| Decoding | Maps | Closeness to own class | To other classes | Margin | Own class highest | Chance |",
                  "|---|---|---|---|---|---|---|"]
        for decoding, block in js["decodings"].items():
            for kind, label in (("seed", "fitted"), ("control", "random")):
                b = block.get(kind)
                if b:
                    lines.append(f"| {decoding} | {b['n']} {label} | {pm(b['target_mean'], b['target_std'])} | "
                                 f"{b['other_mean']:.3f} | {b['margin_mean']:+.3f} ± {b['margin_std']:.3f} | "
                                 f"{pm(b['top1_mean'], b['top1_std'])} | {1 / c:.3f} |")
            fitted, random = block.get("seed"), block.get("control") or {}
            if fitted:   # one row in the shape of the benchmark rows: "top-1" is how often the own class is judged highest
                rows.append({"benchmark": t["benchmark"], "mode": f"translation ({decoding} word), judged by {js['judge']['model']}",
                             "seeds": fitted["n"], "top1": fitted["top1_mean"], "top1_std": fitted["top1_std"], "top5": None,
                             "top5_std": None, "chance_top1": 1 / c, "chance_top5": None,
                             "control_top1": random.get("top1_mean"), "control_top1_std": random.get("top1_std"),
                             "n_scored": next(iter(block["maps"].values()))["n_recordings"], "n_classes": c,
                             "in_fit_share": None, "margin": fitted["margin_mean"], "margin_std": fitted["margin_std"],
                             "control_margin": random.get("margin_mean"), "control_margin_std": random.get("margin_std")})
        lines += ["", "A fitted map says something about the behaviour only if its margin and \"own class highest\" are "
                      "above those of the random maps, which were translated and judged the same way."]
        write_json(run_dir / "result.json", {"run": cfg["run"], "projection": name, "rows": rows})
    text = "\n".join(lines) + "\n"
    if not (run_dir / "RESULT.md").exists() or (run_dir / "RESULT.md").read_text() != text:
        write_atomic(run_dir / "RESULT.md", text)
    return rows


# ------------------------------------------------------------------ one run
def evaluate(path: Path, queue=None, heartbeat: bool = True) -> dict:
    run_dir = RUNS / path.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    old = read_json(run_dir / "state.json", {})
    st = {"run": path.stem, "config": rel(path), "updated": now(), "agent": old.get("agent"),
          "blockers": old.get("blockers", []), "steps": {}}
    try:
        cfg = load_config(path)
    except (ConfigError, yaml.YAMLError) as e:
        st.update(overall=BLOCKED, error=str(e))
        write_json(run_dir / "state.json", st)
        return st
    queue = slurm_queue() if queue is None else queue
    a = cfg["audio"]
    steps = st["steps"]
    steps["audio"] = audio_step(run_dir, [(d, a["unit"]) for d in a["datasets"]], a["model"], queue, "training audio")
    steps["text"] = text_step(run_dir, cfg, queue)
    steps["align"] = align_step(run_dir, cfg, queue, steps["audio"]["state"] == DONE and steps["text"]["state"] == DONE)
    steps["validate"] = validate_step(run_dir, cfg, queue, steps["align"])
    if steps["validate"]["state"] == DONE and steps["align"]["state"] == DONE:
        st["result"] = write_result(run_dir, cfg, steps["align"]["name"])
    states = [steps[s]["state"] for s in STEPS]
    st["inputs"] = {"audio": cfg["audio"], "text": cfg["text"], "validation": cfg["validation"], "note": cfg["note"]}
    st["percent"] = round(100 * sum(steps[s]["progress"][0] / max(1, steps[s]["progress"][1]) for s in STEPS) / len(STEPS))
    open_blockers = [b for b in st["blockers"] if b.get("open")]
    st["overall"] = (DONE if all(s == DONE for s in states) else BLOCKED if open_blockers or
                     (BLOCKED in states and TODO not in states and RUNNING not in states) else
                     TODO if TODO in states else RUNNING if RUNNING in states else BLOCKED)
    st["sha256"], st["projection"] = cfg["sha256"], steps["align"].get("name")
    if old.get("sha256") and old["sha256"] != cfg["sha256"]:
        append(run_dir / "log.jsonl", json.dumps({"time": now(), "agent": "fleet", "kind": "config-changed",
                                                  "text": "the run's YAML changed since the last scan"}))
    if heartbeat and st["agent"] and os.environ.get("HK_AGENT") == st["agent"].get("name"):
        st["agent"]["heartbeat"] = now()  # every `fleet run` of the run's agent is its heartbeat
    write_json(run_dir / "state.json", st)
    return st


def print_run(st: dict) -> None:
    print(f"run      {st['run']}   ({st['config']})")
    if st.get("error"):
        print(f"CONFIG ERROR  {st['error']}")
        return
    ag = st.get("agent")
    print("agent    " + (f"{ag['name']} on {ag['host']}, heard {age_min(ag.get('heartbeat')):.0f} min ago" if ag else
                         "none (fleet take " + st["run"] + ")"))
    print(f"overall  {st['overall'].upper()} ({st.get('percent', 0)} %)" + (f"   projection {st['projection']}" if st.get("projection") else ""))
    for b in st["blockers"]:
        if b.get("open"):
            print(f"BLOCKER  {b['id']} (needs {b.get('needs') or 'a person'}): {b['text']}")
    print()
    for i, name in enumerate(STEPS, 1):
        s = st["steps"][name]
        print(f"{TITLES[name]:<26}{s['state'].upper():<8} {s['progress'][0]}/{s['progress'][1]}  {s.get('detail', '')}")
        for it in s.get("items", []):
            print(f"     {it['state']:<8} {it['entry']}" + (f"   ({it['detail']})" if it.get("detail") else ""))
        for ln in s.get("info", []):
            print(f"     {ln}")
    acts = [(n, a) for n in STEPS for a in st["steps"][n].get("actions", [])]
    print()
    if st["overall"] == DONE:
        print(f"Nothing to do: the run is complete. Result: fleet/runs/{st['run']}/RESULT.md")
    elif not acts:
        print("Nothing to submit now: jobs are running or a step is blocked. Follow the jobs (squeue), then run this "
              "again. Blocked by something only a person can fix: fleet block " + st["run"] + " \"...\"")
    else:
        print("NEXT (in this order; after each, run `fleet run " + st["run"] + "` again):")
        for n, a in acts:
            print(f"\n  [{n}] {a['what']}")
            for c in a["commands"]:
                print(f"      {c}")


def run_dir_of(run: str) -> tuple[Path, Path]:
    path = find_config(run)
    d = RUNS / path.stem
    d.mkdir(parents=True, exist_ok=True)
    return path, d


def cmd_run(args) -> int:
    st = evaluate(find_config(args.run))
    print(json.dumps(st, indent=1)) if args.json else print_run(st)
    return 0 if st["overall"] != BLOCKED else 2


def log_event(run_dir: Path, kind: str, text: str, **extra) -> None:
    append(run_dir / "log.jsonl", json.dumps({"time": now(), "agent": os.environ.get("HK_AGENT") or ME, "kind": kind,
                                              "text": text, **{k: v for k, v in extra.items() if v}}))


def cmd_take(args) -> int:
    path, d = run_dir_of(args.run)
    st = read_json(d / "state.json", {"run": path.stem, "config": rel(path), "blockers": [], "steps": {}})
    cur = st.get("agent")
    name = args.agent or os.environ.get("HK_AGENT") or f"{path.stem[:24]}-{secrets.token_hex(2)}"
    if cur and cur["name"] != name and age_min(cur.get("heartbeat")) < AGENT_STALE_MIN and not args.force:
        print(f"{path.stem} is run by {cur['name']} on {cur['host']} (heard {age_min(cur.get('heartbeat')):.0f} min ago); "
              f"--force only if that agent is gone", file=sys.stderr)
        return TAKEN
    st["agent"] = {"name": name, "user": ME, "host": socket.gethostname(), "since": now(), "heartbeat": now()}
    write_json(d / "state.json", st)
    os.environ["HK_AGENT"] = name
    log_event(d, "take", f"{name} took the run" + (f" over from {cur['name']}" if cur and cur["name"] != name else ""))
    print(f"export HK_AGENT={name}")
    return 0


def cmd_release(args) -> int:
    path, d = run_dir_of(args.run)
    st = read_json(d / "state.json", {})
    if st.get("agent"):
        log_event(d, "release", args.note or "")
        st["agent"] = None
        write_json(d / "state.json", st)
    for c in claims():
        if c.get("run") == path.stem:
            print(f"note: the run still holds the shared claim {c['resource']} (fleet unclaim {c['resource']})")
    return 0


def cmd_log(args) -> int:
    _, d = run_dir_of(args.run)
    log_event(d, "log", args.text, step=args.step, jobs=args.jobs)
    return 0


def cmd_note(args) -> int:
    _, d = run_dir_of(args.run)
    append(d / "NOTES.md", f"- {time.strftime('%Y-%m-%d %H:%M')} {os.environ.get('HK_AGENT') or ME}: {args.text}")
    return 0


def cmd_block(args) -> int:
    _, d = run_dir_of(args.run)
    st = read_json(d / "state.json", {"blockers": []})
    bid = time.strftime("%m%d-%H%M-") + secrets.token_hex(1)
    st.setdefault("blockers", []).append({"id": bid, "open": True, "opened": now(), "text": args.text,
                                          "needs": args.needs, "step": args.step,
                                          "by": os.environ.get("HK_AGENT") or ME})
    write_json(d / "state.json", st)
    log_event(d, "blocked", args.text, needs=args.needs, step=args.step, blocker=bid)
    print(bid)
    return 0


def cmd_unblock(args) -> int:
    _, d = run_dir_of(args.run)
    st = read_json(d / "state.json", {"blockers": []})
    hit = [b for b in st.get("blockers", []) if b["id"] == args.id]
    if not hit:
        sys.exit(f"no blocker {args.id} in run {d.name}")
    hit[0].update(open=False, resolved=now(), resolution=args.note or "")
    write_json(d / "state.json", st)
    log_event(d, "unblocked", args.note or "", blocker=args.id)
    return 0


# ------------------------------------------------------------------ shared claims (a job that several runs need)
def claims() -> list[dict]:
    return [r for p in sorted((SHARED / "claims").glob("*.json")) if (r := read_json(p))]


def cmd_claim(args) -> int:
    path = SHARED / "claims" / f"{safe(args.resource)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"resource": args.resource, "run": Path(args.run).stem, "agent": os.environ.get("HK_AGENT") or ME, "since": now()}
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o664)  # atomic: only one run wins
    except FileExistsError:
        held = read_json(path, {})
        if held.get("run") == rec["run"]:
            print(f"already yours: {args.resource}")
            return 0
        if age_min(held.get("since")) > CLAIM_STALE_H * 60:
            write_json(path, rec)
            print(f"claimed (the claim of run {held.get('run')} was older than {CLAIM_STALE_H} h): {args.resource}")
            return 0
        print(f"{args.resource} is being made by run {held.get('run')} ({held.get('agent')}, since {held.get('since')}): "
              "do not submit it again; wait, `fleet run` shows when it is done")
        return TAKEN
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(rec, indent=1) + "\n")
    print(f"claimed: {args.resource}")
    return 0


def cmd_unclaim(args) -> int:
    (SHARED / "claims" / f"{safe(args.resource)}.json").unlink(missing_ok=True)
    return 0


# ------------------------------------------------------------------ the fleet: all runs
def collect() -> dict:
    queue = slurm_queue()
    runs = []
    for p in all_configs():
        try:
            runs.append(evaluate(p, queue, heartbeat=False))
        except Exception as e:  # one broken run must not hide the others
            runs.append({"run": p.stem, "config": rel(p), "overall": BLOCKED, "error": f"{type(e).__name__}: {e}",
                         "steps": {}, "blockers": [], "agent": None})
    by: dict[str, dict[str, int]] = {}
    for j in queue:
        kind = j["name"].split("_", 1)[0] if "_" in j["name"] else "other"
        by.setdefault(f"{j['user']}:{kind}", {"R": 0, "PD": 0})
        by[f"{j['user']}:{kind}"]["R" if j["state"] == "R" else "PD"] += 1
    out = sh(["sacct", "-u", ME, "-S", "now-2hours", "-X", "-n", "-P", "-o", "JobID,JobName%80,State"], 60).stdout
    failed = [ln.split("|") for ln in out.splitlines() if ln.count("|") == 2 and
              ln.split("|")[2].split()[0] in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL")]
    behind = sh(["git", "-C", str(REPO), "rev-list", "--count", "HEAD..origin/main"]).stdout.strip()
    st = {"time": now(), "host": socket.gethostname(), "runs": runs, "queue": by, "claims": claims(),
          "failed_2h": [{"id": f[0], "name": f[1], "state": f[2]} for f in failed[-20:]],
          "repo": {"branch": sh(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip(),
                   "head": sh(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"]).stdout.strip(),
                   "behind_origin_main": int(behind) if behind.isdigit() else None}}
    st["problems"] = find_problems(st)
    return st


def find_problems(st: dict) -> list[dict]:
    high, warn = [], []
    if not HF_CACHE.is_dir():
        high.append((f"shared Hugging Face cache is missing: {HF_CACHE}", "fleet/reports/2026-11-28_storage-audit.md, H1"))
    causes: dict[str, list[str]] = {}
    idle, silent = [], []
    for r in st["runs"]:
        if r.get("error"):
            high.append((f"run {r['run']}: {r['error']}", f"fix {r['config']} (fleet/configs/README.md)"))
            continue
        for b in r["blockers"]:
            if b.get("open"):
                high.append((f"run {r['run']}: blocker {b['id']} (needs {b.get('needs') or 'a person'}): {b['text']}",
                             f"resolve it, then: fleet unblock {r['run']} {b['id']} --note '<what was done>'"))
        for name in STEPS:
            s_ = r["steps"].get(name, {})
            blocked = [it for it in s_.get("items", []) if it["state"] == BLOCKED]
            for it in blocked:
                causes.setdefault(f"{TITLES[name]}: {it['detail']}", []).append(r["run"])
            if s_.get("state") == BLOCKED and not blocked:
                causes.setdefault(f"{TITLES[name]}: {s_.get('detail')}", []).append(r["run"])
        ag = r.get("agent")
        if r["overall"] != DONE:
            if ag and age_min(ag.get("heartbeat")) > AGENT_STALE_MIN:
                silent.append(f"{r['run']} (agent {ag['name']}, {age_min(ag.get('heartbeat')):.0f} min)")
            elif not ag and r["overall"] in (TODO, RUNNING):
                idle.append(r["run"])
    for cause, runs in sorted(causes.items(), key=lambda kv: -len(kv[1])):
        runs = sorted(set(runs))
        warn.append((f"{len(runs)} run{'s' if len(runs) != 1 else ''} blocked at {cause}",
                     "the cause names who can fix it; runs: " + ", ".join(runs[:3]) + (" …" if len(runs) > 3 else "")))
    if silent:
        warn.append((f"{len(silent)} run(s) with a silent agent: " + ", ".join(silent[:4]),
                     "look at the session; if it is gone start a new agent on the run: it continues from "
                     "fleet/runs/<run>/ (fleet take --force)"))
    if idle:
        warn.append((f"{len(idle)} run(s) can move and have no agent: " + ", ".join(idle[:3]) + (" …" if len(idle) > 3 else ""),
                     "start agents (fleet/README.md): fleet/scripts/launch.sh <run> | --all"))
    if st["failed_2h"]:
        names = ", ".join(sorted({f["name"] for f in st["failed_2h"]})[:6])
        high.append((f"{len(st['failed_2h'])} of your Slurm jobs failed in the last 2 h ({names})",
                     "the run's agent reads the log in fleet/runs/<run>/logs/ and fixes it: fleet/PIPELINE.md section 9"))
    for c in st["claims"]:
        if age_min(c.get("since")) > CLAIM_STALE_H * 60:
            warn.append((f"shared claim {c['resource']} of run {c['run']} is older than {CLAIM_STALE_H} h",
                         f"fleet unclaim {c['resource']} if no job is making it"))
    if st["repo"].get("behind_origin_main"):
        warn.append((f"checkout is {st['repo']['behind_origin_main']} commits behind origin/main (branch "
                     f"{st['repo']['branch']})", "update it: jobs read plans and code from this checkout"))
    return [{"severity": "high", "what": w, "fix": f} for w, f in high] + \
           [{"severity": "warn", "what": w, "fix": f} for w, f in warn]


LETTER = {DONE: "✓", RUNNING: "…", TODO: "→", WAITING: "·", BLOCKED: "✗"}


def render(st: dict) -> str:
    runs = st["runs"]
    count: dict[str, int] = {}
    for r in runs:
        count[r["overall"]] = count.get(r["overall"], 0) + 1
    L = ["# Fleet status", "", f"*{st['time']} (UTC) on {st['host']}, checkout `{st['repo']['branch']}` @ "
         f"`{st['repo']['head']}`. Written by `fleet status`; do not edit.*", "",
         f"{len(runs)} runs: " + (", ".join(f"{n} {k}" for k, n in sorted(count.items())) or "none"), "",
         "Steps: ✓ done, … jobs running, → the agent can act now, · waiting for an earlier step, ✗ blocked.", "",
         "| Run (= agent's folder) | Overall | 1 audio | 2 text | 3 align | 4 validate | Agent | Heard | Where it stands |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        ag = r.get("agent")
        cells = " | ".join(LETTER.get(r["steps"].get(s, {}).get("state"), "?")
                           + (" {}/{}".format(*r["steps"][s]["progress"]) if r["steps"].get(s) else "") for s in STEPS)
        first = next((f"{s}: {r['steps'][s].get('detail') or r['steps'][s]['state']}" for s in STEPS
                      if r["steps"].get(s, {}).get("state") not in (DONE, None)), "complete")
        if r.get("error"):
            first = "config error: " + r["error"]
        L.append(f"| `{r['run']}` | {r['overall']} {r.get('percent', 0)} % | {cells} | {ag['name'] if ag else '–'} | "
                 f"{(str(round(age_min(ag.get('heartbeat')))) + ' min') if ag else '–'} | {first[:140]} |")
    L += ["", "## Problems", ""]
    L += [f"- **{p['severity']}**: {p['what']}\n  - fix: {p['fix']}" for p in st["problems"]] or ["None."]
    L += ["", "## Slurm", "", "| User:kind | Running | Pending |", "|---|---|---|"]
    L += [f"| {k} | {v['R']} | {v['PD']} |" for k, v in sorted(st["queue"].items())]
    if st["claims"]:
        L += ["", "Shared jobs in progress: " + "; ".join(f"`{c['resource']}` (run {c['run']})" for c in st["claims"])]
    done = [r for r in runs if r["overall"] == DONE]
    if done:
        L += ["", "## Results of finished runs", "",
              "| Run | Benchmark | Mode | Top-1 | Chance | Random maps | In fit |", "|---|---|---|---|---|---|---|"]
        for r in done:
            for row in (read_json(RUNS / r["run"] / "result.json") or {}).get("rows", []):
                L.append(f"| `{r['run']}` | `{row['benchmark']}` | {row['mode']} | {row['top1']:.3f} | "
                         f"{row['chance_top1']:.3f} | " + (f"{row['control_top1']:.3f}" if row["control_top1"] is not None
                                                           else "–")
                         + (f" | {row['in_fit_share']:.0%} |" if row["in_fit_share"] is not None else " | – |"))
    return "\n".join(L) + "\n"


def save_status(st: dict, publish: bool) -> None:
    text = render(st)
    write_json(SHARED / "status.json", st)
    write_atomic(SHARED / "STATUS.md", text)
    counts: dict[str, int] = {}
    for r in st["runs"]:
        counts[r["overall"]] = counts.get(r["overall"], 0) + 1
    append(SHARED / "progress.jsonl", json.dumps({"time": st["time"], "runs": counts, "problems": len(st["problems"])}))
    if publish:
        publish_snapshot(st)


def tail(path: Path, n: int) -> list[str]:
    try:
        return path.read_text().splitlines()[-n:]
    except OSError:
        return []


def snapshot(st: dict) -> dict:
    """What the dashboard reads: one entry per run (= per agent) with its progress along the four pipeline steps.
    The format is a contract with the dashboard app (fleet/dashboard/README.md); bump `schema` when it changes."""
    agents = []
    for r in st["runs"]:
        ag = r.get("agent")
        silent = age_min(ag.get("heartbeat")) if ag else None
        steps = []
        for key in STEPS:
            s_ = r["steps"].get(key) or {}
            done, total = s_.get("progress", [0, 1])
            steps.append({"key": key, "title": TITLES[key], "state": s_.get("state", BLOCKED), "done": done,
                          "total": total, "detail": s_.get("detail", ""),
                          "items": [{"entry": i["entry"].strip(), "state": i["state"], "detail": i.get("detail", "")}
                                    for i in s_.get("items", [])],
                          "next": [a["what"] for a in s_.get("actions", [])]})
        d = RUNS / r["run"]
        agents.append({
            "run": r["run"], "config": r["config"], "inputs": r.get("inputs"), "overall": r["overall"],
            "percent": r.get("percent", 0), "projection": r.get("projection"), "error": r.get("error"),
            "agent": ({"name": ag["name"], "user": ag.get("user"), "host": ag.get("host"), "since": ag.get("since"),
                       "heartbeat": ag.get("heartbeat"), "silent_min": round(silent, 1),
                       "alive": silent <= AGENT_STALE_MIN} if ag else None),
            "steps": steps, "blockers": [b for b in r.get("blockers", []) if b.get("open")],
            "events": [json.loads(x) for x in tail(d / "log.jsonl", 8) if x.startswith("{")],
            "notes": tail(d / "NOTES.md", 5), "result": r.get("result", []), "updated": r.get("updated")})
    counts: dict[str, int] = {}
    for r in st["runs"]:
        counts[r["overall"]] = counts.get(r["overall"], 0) + 1
    # the store entries all runs need, each once: what actually has to be computed
    work: dict[str, dict[str, dict]] = {"audio": {}, "text": {}}
    for r in st["runs"]:
        for key, bucket in (("audio", "audio"), ("text", "text"), ("validate", "audio")):
            for i in (r["steps"].get(key) or {}).get("items", []):
                entry = i["entry"].strip().removeprefix("needs ").strip()
                if entry.startswith(("audio/", "text/")):
                    w = work[bucket].setdefault(entry, {"entry": entry, "state": i["state"], "detail": i.get("detail", ""),
                                                        "runs": set()})
                    w["runs"].add(r["run"])
    shared = {k: [{**w, "runs": len(w["runs"])} for w in sorted(v.values(), key=lambda w: w["entry"])]
              for k, v in work.items()}
    history = [json.loads(x) for x in tail(SHARED / "progress.jsonl", 300) if x.startswith("{")]
    return {"schema": 1, "generated": st["time"], "host": st["host"], "checkout": st["repo"],
            "steps": [{"key": k, "title": TITLES[k]} for k in STEPS], "summary": {"runs": len(agents), **counts},
            "agents": agents, "work": shared, "problems": st["problems"], "slurm": st["queue"], "claims": st["claims"],
            "history": history}


def publish_snapshot(st: dict) -> None:
    """Write fleet.json, the page (with the snapshot inlined as a fallback) and STATUS.md into the dashboard folder,
    atomically, and keep the dashboard app there (server.py, run.sh) equal to fleet/dashboard/ in this checkout.
    The app only ever reads these files; nothing here needs it to be running."""
    try:
        PUBLISH.mkdir(parents=True, exist_ok=True)
        try:
            import shutil
            shutil.chown(PUBLISH, group=(BASE / "embeddings").group())  # the parent has no setgid bit (D5)
            os.chmod(PUBLISH, 0o2775)
        except (OSError, LookupError):
            pass
        snap = snapshot(st)
        write_json(PUBLISH / "fleet.json", snap)
        write_atomic(PUBLISH / "STATUS.md", render(st))
        page = FLEET_PAGE.read_text() if FLEET_PAGE.is_file() else None
        if page:
            data = json.dumps(snap).replace("</", "<\\/")
            write_atomic(PUBLISH / "index.html", '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n<meta '
                         'name="viewport" content="width=device-width, initial-scale=1">\n'
                         + page.replace("/*__FLEET_JSON__*/null", data))
        for name in ("server.py", "run.sh"):  # the dashboard app itself lives next to its data
            src = FLEET_PAGE.parent / name
            if src.is_file() and (not (PUBLISH / name).exists() or (PUBLISH / name).read_bytes() != src.read_bytes()):
                write_atomic(PUBLISH / name, src.read_text())
                os.chmod(PUBLISH / name, 0o775)
        print(f"published {len(snap['agents'])} runs to {PUBLISH}/fleet.json", file=sys.stderr)
    except OSError as e:
        print(f"could not publish to {PUBLISH}: {e}", file=sys.stderr)


def cmd_status(args) -> int:
    st = collect()
    print(json.dumps(st, indent=1) if args.json else render(st))
    save_status(st, args.publish)
    return 0


def cmd_doctor(args) -> int:
    st = collect()
    for p in st["problems"]:
        print(f"{p['severity'].upper():5s} {p['what']}\n      fix: {p['fix']}")
    if not st["problems"]:
        print("no problems found")
    return 1 if any(p["severity"] == "high" for p in st["problems"]) else 0


def cmd_watch(args) -> int:
    while True:
        st = collect()
        save_status(st, args.publish)
        print(time.strftime("%H:%M") + "  " + "  ".join(
            f"{r['run']}[{''.join(LETTER.get(r['steps'].get(s, {}).get('state'), '?') for s in STEPS)}]"
            for r in st["runs"]), flush=True)
        for p in st["problems"]:
            print(f"        {p['severity'].upper()} {p['what']}", flush=True)
        if args.once:
            return 0
        time.sleep(args.every)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *spec):
        p = sub.add_parser(name)
        for flags, kw in spec:
            p.add_argument(*flags, **kw)
        p.set_defaults(fn=fn)

    run = (("run",), {"help": "run name (config file name without .yaml) or path"})
    add("run", cmd_run, run, (("--json",), {"action": "store_true"}))
    add("take", cmd_take, run, (("--agent",), {}), (("--force",), {"action": "store_true"}))
    add("release", cmd_release, run, (("--note",), {}))
    add("log", cmd_log, run, (("text",), {}), (("--step",), {"choices": STEPS}), (("--jobs",), {}))
    add("note", cmd_note, run, (("text",), {}))
    add("block", cmd_block, run, (("text",), {}), (("--needs",), {}), (("--step",), {"choices": STEPS}))
    add("unblock", cmd_unblock, run, (("id",), {}), (("--note",), {}))
    add("claim", cmd_claim, (("resource",), {}), (("--run",), {"required": True}))
    add("unclaim", cmd_unclaim, (("resource",), {}))
    add("status", cmd_status, (("--json",), {"action": "store_true"}), (("--publish",), {"action": "store_true"}))
    add("publish", lambda a: (save_status(collect(), True), 0)[1])
    add("doctor", cmd_doctor)
    add("watch", cmd_watch, (("--every",), {"type": int, "default": 600}), (("--once",), {"action": "store_true"}),
        (("--publish",), {"action": "store_true"}))
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
