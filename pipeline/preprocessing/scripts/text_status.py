"""Snapshot of the text-embedding pipeline for the status dashboard (one row per dataset x list x model).

Reads the plan below and the disk state under ~/embeddings/text (layout: src/hackatum/cache.py) and writes
JSON files that the dashboard uploads as its sources:

    text_embeddings.json   one row per planned (dataset, list, model): status, shapes, size, format check
    bow_lists.json         one row per embedded word: dataset, list, animal, row, text

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -I pipeline/preprocessing/scripts/text_status.py --out <folder>

Status values: done (meta.json + all layer files), running (a .<model>.tmp-* folder exists), todo (ready to run),
blocked (no encoder wrapper yet), held (variant not in scope yet), bad (done but the format check failed).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_text_layers import BOW, DATASETS, MODELS_SPEC  # noqa: E402

from hackatum import cache  # noqa: E402

# Plan, in run order (decided 2026-11-28): 4 Hugging Face LMs x every dataset with a bag-of-words folder x the 5
# word lists. All four are mean pooling over the bare word (src/hackatum/encoders/text/hf_llm.py).
MODELS = [
    {"model": "qwen3_8b_mean", "encoder": "Qwen/Qwen3-8B", "pooling": "mean over tokens, bare word", "env": "hk-text"},
    {"model": "llama_13b_mean", "encoder": "huggyllama/llama-13b", "pooling": "mean over tokens, bare word",
     "env": "hk-text"},
    {"model": "gemma3_27b_mean", "encoder": "google/gemma-3-27b-pt", "pooling": "mean over tokens, bare word",
     "env": "hk-text"},
    {"model": "qwen3_32b_mean", "encoder": "Qwen/Qwen3-32B", "pooling": "mean over tokens, bare word",
     "env": "hk-text"},
]
PLAN_LISTS = ("words_20", "words_30", "words_40", "words_50", "words_100")  # labels.yaml is not in this plan
IN_SCOPE_LISTS = set(PLAN_LISTS)


def format_check(d: Path, n_texts: int) -> tuple[bool, str, dict]:
    meta = json.loads((d / "meta.json").read_text())
    problems = []
    for k in meta["layers"]:
        f = d / f"layer_{k:02d}.npy"
        if not f.exists():
            problems.append(f"missing layer_{k:02d}")
            continue
        x = np.load(f, mmap_mode="r")
        if x.shape != (n_texts, meta["dim"]):
            problems.append(f"layer_{k:02d} shape {x.shape}")
        elif x.dtype != np.float16:
            problems.append(f"layer_{k:02d} dtype {x.dtype}")
    collapsed = meta.get("checks", {}).get("collapsed_layers")
    if collapsed is None:
        problems.append("no collapse check (made before the attention-sink fix)")
    elif collapsed:
        problems.append(f"collapsed layers {collapsed[0]}-{collapsed[-1]}")
    pad = meta.get("checks", {}).get("padding_invariance_min_cosine")
    if pad is not None and pad < 0.99:
        problems.append(f"padding cosine {pad:.3f}")
    return not problems, "; ".join(problems), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="folder for the JSON snapshot files")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, words = [], []
    for ds, animals in DATASETS.items():
        for lst in PLAN_LISTS:
            if not (BOW / ds / f"{lst}.yaml").exists():
                continue  # only datasets with this bag-of-words list are planned
            texts = [(", ".join(animals), t) for t in yaml.safe_load((BOW / ds / f"{lst}.yaml").read_text())]
            words += [{"dataset": ds, "list": lst, "animal": a, "row": i, "text": t}
                      for i, (a, t) in enumerate(texts)]
            for m in MODELS:
                d = cache.text_layer_dir(ds, lst, m["model"])
                r = {"dataset": ds, "list": lst, "model": m["model"], "encoder": m["encoder"],
                     "pooling": m["pooling"], "env": m["env"], "animals": ", ".join(animals),
                     "n_texts": len(texts), "n_layers": None, "dim": None, "gb": 0.0, "format_ok": None,
                     "problems": "", "created": None}
                if (d / "meta.json").exists():
                    ok, problems, meta = format_check(d, len(texts))
                    r |= {"status": "done" if ok else "bad", "format_ok": ok, "problems": problems,
                          "n_layers": len(meta["layers"]), "dim": meta["dim"], "created": meta.get("created"),
                          "gb": round(sum(f.stat().st_size for f in d.glob("layer_*.npy")) / 1e9, 4)}
                elif list(d.parent.glob(f".{m['model']}.tmp-*")):
                    r["status"] = "running"
                elif m.get("held"):
                    r["status"] = f"held: {m['held']}"
                elif m["model"] not in MODELS_SPEC:
                    r["status"] = "blocked: no encoder wrapper yet"
                elif lst not in IN_SCOPE_LISTS:
                    r["status"] = "held: variant not in scope yet"
                else:
                    r["status"] = "todo"
                rows.append(r)
    (out / "text_embeddings.json").write_text(json.dumps(rows, indent=1))
    (out / "bow_lists.json").write_text(json.dumps(words, indent=1))
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    counts = {s: sum(r["status"].split(":")[0] == s for r in rows) for s in ("done", "running", "todo", "blocked",
                                                                           "held", "bad")}
    print(f"{stamp}: {len(rows)} planned runs {counts} -> {out}")


if __name__ == "__main__":
    main()
