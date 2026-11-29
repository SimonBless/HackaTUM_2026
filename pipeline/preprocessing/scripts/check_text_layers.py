"""CPU-only checks of stored text-layer embeddings (~/embeddings/text), one JSON report per run.

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -I pipeline/preprocessing/scripts/check_text_layers.py --models qwen3_8b_mean --datasets meerkat --lists labels

Checks per (dataset, list, model): meta.json present, one file per layer with [n_texts, dim] rows, all finite, the
checks recorded at embedding time (padding invariance for mean pooling, generation lengths for gen pooling), and a
nearest-neighbour sanity print of the last layer for the `labels` list. Exit code 1 if any hard check fails.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# this checkout's src/ first: with a shared env whose `hackatum` is installed editable from another checkout, the code of
# the checkout this script lives in must win
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3] / "src"))


import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from hackatum import cache
from hackatum.paths import REPO_ROOT

LISTS = ("labels", "words_20", "words_30", "words_40", "words_50", "words_100", "eval")  # eval: optional
REPORTS = REPO_ROOT / "pipeline" / "preprocessing" / "reports"


def check_one(dataset, list_name, model) -> dict:
    d = cache.text_layer_dir(dataset, list_name, model)
    r = {"dataset": dataset, "list": list_name, "model": model, "ok": False}
    if not (d / "meta.json").exists():
        return r | {"error": "missing meta.json"}
    meta = json.loads((d / "meta.json").read_text())
    texts = pd.read_parquet(cache.text_list_dir(dataset, list_name) / "texts.parquet")["text"].tolist()
    errors = []
    for k in meta["layers"]:
        x = np.load(d / f"layer_{k:02d}.npy")
        if x.shape != (len(texts), meta["dim"]):
            errors.append(f"layer {k}: shape {x.shape}, expected {(len(texts), meta['dim'])}")
        if not np.isfinite(x.astype(np.float32)).all():
            errors.append(f"layer {k}: non-finite values")
    collapsed = meta["checks"].get("collapsed_layers")
    if collapsed is None:
        errors.append("no collapse check recorded (run made before the attention-sink fix)")
    elif collapsed:
        errors.append(f"collapsed layers (all rows cosine > 0.999): {collapsed}")
    pad = meta["checks"].get("padding_invariance_min_cosine")
    if pad is not None and pad < 0.99:
        errors.append(f"padding invariance cosine {pad:.4f} < 0.99")
    r |= {"n_texts": len(texts), "n_layers": len(meta["layers"]), "dim": meta["dim"],
          "padding_invariance_min_cosine": pad, "generated_tokens": meta.get("generated_tokens"),
          "errors": errors, "ok": not errors}
    if list_name == "labels":
        x = np.load(d / f"layer_{meta['last_layer']:02d}.npy").astype(np.float32)
        x = x - x.mean(0)
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        s = x @ x.T
        np.fill_diagonal(s, -np.inf)
        r["nearest_neighbour_last_layer"] = {t: texts[int(s[i].argmax())] for i, t in enumerate(texts)}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--datasets", required=True, help="comma list or all (= every configs/bag_of_words folder)")
    ap.add_argument("--lists", default="labels")
    args = ap.parse_args()
    lists = list(LISTS) if args.lists == "all" else args.lists.split(",")
    bow = REPO_ROOT / "configs" / "bag_of_words"
    datasets = (sorted(p.name for p in bow.iterdir() if p.is_dir()) if args.datasets == "all"
                else args.datasets.split(","))
    # bag-of-words lists need their YAML; other lists (text sets, captions) are checked when their folder exists
    res = [check_one(a, l, m) for a in datasets for l in lists for m in args.models.split(",")
           if (bow / a / f"{l}.yaml").exists() or (l not in LISTS and cache.text_list_dir(a, l).exists())]
    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    out = REPORTS / f"text_layers_check_{args.datasets.replace(',', '+')}_{stamp}.json"
    out.write_text(json.dumps(res, indent=1))
    for r in res:
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['dataset']:20s} {r['list']:10s} {r['model']:15s} "
              f"{r.get('n_texts')}x{r.get('dim')} layers={r.get('n_layers')} {r.get('errors') or r.get('error') or ''}")
    print(f"report -> {out}")
    sys.exit(0 if all(r["ok"] for r in res) else 1)


if __name__ == "__main__":
    main()
