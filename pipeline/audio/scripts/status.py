"""Write the pipeline status as three JSON files (for the status dashboard and for agents):

    webdatasets.json   one row per planned webdataset: built / building / pending, size, labels
    embeddings.json    one row per planned (dataset, window, model): done / running / todo / blocked, format check
    examples.json      one example sample per built webdataset: metadata JSON + audio (FLAC, first 4 s, as a data URL;
                       also written to <out>/audio/<dataset>.flac)

    python -I pipeline/audio/scripts/status.py --out <dir>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/audio (audio_pipeline)

import argparse  # noqa: E402
import base64  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import soundfile as sf  # noqa: E402
import yaml  # noqa: E402

from audio_pipeline import emb_store as es  # noqa: E402
from audio_pipeline.wds import WEBDATASETS  # noqa: E402

PLAN = Path(__file__).resolve().parents[1] / "configs" / "embedding_plan.yaml"
ENVS = Path(os.environ.get("HK_ENV_ROOT", os.path.expanduser("~/miniconda3/envs")))


def env_python(m: dict) -> Path:
    """Python of a plan model's env: `env` is a name under ENVS or an absolute env path."""
    e = Path(m["env"])
    return (e if e.is_absolute() else ENVS / e) / "bin" / "python"
COORD = Path(os.environ.get("HK_EMB_COORD", os.path.expanduser("~/embeddings/coordination")))
EXAMPLE_MAX_S = 4.0


def _datasets(plan):
    for d in plan["datasets"]:
        yield (d, None) if isinstance(d, str) else (d["name"], d.get("status"))


def webdatasets(plan) -> list[dict]:
    rows = []
    for name, planned in _datasets(plan):
        d = WEBDATASETS / name
        r = dict(dataset=name, status=planned if planned in ("pending", "postponed") else "todo", samples=None,
                 hours=None,
                 flac_gb=None, behavior_label_kinds=None, n_behavior_labels=None, sample_rates=None, built=None)
        if (d / "info.json").exists():
            i = json.loads((d / "info.json").read_text())
            kinds = {k: v for k, v in i["behavior_label_kind"].items() if k != "<none>"}
            r.update(status="built", samples=i["n_samples"], hours=i["total_hours"], flac_gb=i["total_flac_gb"],
                     behavior_label_kinds=", ".join(f"{k} ({v})" for k, v in kinds.items()) or "none",
                     n_behavior_labels=len(i["behavior_labels"]),
                     sample_rates=", ".join(sorted({f"{int(s) / 1000:g} kHz" for s in i["sample_rates"]})),
                     built=i["built"])
        elif (WEBDATASETS / f"{name}.partial").exists():
            r["status"] = "building"
        rows.append(r)
    return rows


def embeddings(plan, built: set[str]) -> list[dict]:
    rows = []
    for name, planned in _datasets(plan):
        for m in plan["models"]:
            if m.get("datasets") and name not in m["datasets"]:
                continue
            for w in plan["windows"]:
                md = es.model_dir(name, w, m["name"])
                r = dict(dataset=name, window=w, model=m["name"], group=m["group"], env=m["env"],
                         framework=m.get("framework", "pytorch"), status="todo", n_windows=None, n_layers=None,
                         dim=None, gb=None, format_ok=None, problems=None, created=None)
                if (md / "meta.json").exists():
                    meta = es.info(name, w, m["name"])
                    probs = es.validate(name, w, m["name"], check_values=False)
                    r.update(status="done", n_windows=meta["n_windows"], n_layers=len(meta["layers"]),
                             dim=meta["dims"][str(meta["default_layer"])],
                             gb=round(sum(p.stat().st_size for p in md.glob("layer_*.npy")) / 1e9, 3),
                             format_ok=not probs, problems="; ".join(probs) or None, created=meta["created"])
                elif md.with_name(md.name + ".partial").exists() or md.with_name(md.name + ".parts").exists():
                    r["status"] = "running"
                elif m.get("postponed") or (planned == "postponed" and not m.get("run_on_postponed")):
                    r["status"] = "postponed"
                elif hold := next((h for h in plan.get("hold", []) if h["dataset"] == name and w in h["windows"]
                                   and m["name"] in h.get("models", [m["name"]])), None):
                    r["status"] = f"held: {hold['reason']}"
                elif not env_python(m).exists():
                    r["status"] = f"blocked: env {m['env']} missing"
                elif m.get("wrapper") is False:
                    r["status"] = "blocked: no wrapper yet"
                elif name not in built:
                    r["status"] = "blocked: webdataset not built"
                rows.append(r)
    return rows


def examples(built: list[str], out: Path) -> list[dict]:
    rows = []
    (out / "audio").mkdir(parents=True, exist_ok=True)
    for name in built:
        idx_shards = sorted((WEBDATASETS / name).glob(f"{name}-*.tar"))
        pick = None
        for key, meta, flac in es._tar_samples(idx_shards[0]):
            if pick is None or (meta["behavior_label"] and not pick[1]["behavior_label"]):
                pick = (key, meta, flac)
            if pick[1]["behavior_label"] and pick[1]["audio"]["duration_s"] > 0.2:
                break
        key, meta, flac = pick
        x, sr = sf.read(io.BytesIO(flac), dtype="int32", always_2d=True)
        clip = x[: int(EXAMPLE_MAX_S * sr)]
        info = sf.info(io.BytesIO(flac))
        sf.write(out / "audio" / f"{name}.flac", clip, sr, format="FLAC", subtype=info.subtype)
        shown = dict(meta)
        shown["original"] = {k: v for k, v in list(meta["original"].items())[:12]}
        rows.append(dict(dataset=name, key=key, behavior_label=meta["behavior_label"],
                         behavior_label_kind=meta["behavior_label_kind"], species=meta["species"],
                         duration_s=round(meta["audio"]["duration_s"], 3), sample_rate=meta["audio"]["sample_rate"],
                         channels=meta["audio"]["channels"], clipped_to_s=EXAMPLE_MAX_S
                         if meta["audio"]["duration_s"] > EXAMPLE_MAX_S else None,
                         audio_file=f"audio/{name}.flac", json=json.dumps(shown, indent=1, ensure_ascii=False),
                         audio_data_url="data:audio/flac;base64," + base64.b64encode(
                             (out / "audio" / f"{name}.flac").read_bytes()).decode()))
    return rows


def workers() -> list[dict]:
    """Feeder heartbeats (COORD/workers/*.json) plus the last notes from COORD/NOTES.md."""
    rows = []
    for p in sorted((COORD / "workers").glob("*.json")):
        try:
            w = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        sc = w.get("scope") or {}
        rows.append(dict(kind="worker", user=w.get("user"), at=w.get("updated"), running=w.get("running"),
                         pending=w.get("pending"), waiting=w.get("waiting_in_scope"),
                         text="scope: " + ", ".join(f"{k}={v}" for k, v in sc.items()) if sc else (w.get("note") or "")))
    notes = (COORD / "NOTES.md").read_text().splitlines() if (COORD / "NOTES.md").exists() else []
    for line in [n for n in notes if n.startswith("- ")][-8:]:
        m = re.match(r"- (\d{4}-\d\d-\d\d \d\d:\d\d) ([^:]+): (.*)", line)
        rows.append(dict(kind="note", user=m[2] if m else None, at=m[1] if m else None, running=None, pending=None,
                         waiting=None, text=m[3] if m else line[2:]))
    return rows


def main() -> None:
    os.umask(0o002)  # everything we write is shared with the shared group
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-examples", action="store_true")
    a = ap.parse_args()
    plan = yaml.safe_load(PLAN.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    wd = webdatasets(plan)
    built = [r["dataset"] for r in wd if r["status"] == "built"]
    em = embeddings(plan, set(built))
    stamp = time.strftime("%Y-%m-%d %H:%M %Z")
    # plain arrays of rows (what the dashboard reads); the time of this snapshot is in generated.txt
    (a.out / "webdatasets.json").write_text(json.dumps(wd, indent=1))
    (a.out / "embeddings.json").write_text(json.dumps(em, separators=(",", ":")))
    if not a.no_examples:
        (a.out / "examples.json").write_text(json.dumps(examples(built, a.out), ensure_ascii=False))
    (a.out / "workers.json").write_text(json.dumps(workers(), indent=1))
    (a.out / "generated.txt").write_text(stamp + "\n")
    done = sum(r["status"] == "done" for r in em)
    print(f"{stamp}: {len(built)}/{len(wd)} webdatasets built, {done}/{len(em)} embedding runs done -> {a.out}")


if __name__ == "__main__":
    main()
