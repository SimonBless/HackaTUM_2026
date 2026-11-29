"""Vocabulary comparison for the map report page: which words does each selection method pick, and how good are they?

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -s pipeline/alignment/scripts/bridge_vocab_report.py --run 2026-11-28_bridge_dswp_wham
    $PY -s pipeline/alignment/scripts/bridge_vocab_report.py --all          # every finished run of the bridge plan

Published so far only for the sperm whale run (a teammate, 2026-11-29). A run folder named <run>__<anything> with the
same experiment and further maps (e.g. <run>__nce: the contrastive maps) is merged in.

Nothing is computed here: it reshapes what dog_bridge.py already wrote for a run (selections.json = the word lists
of every method, results.csv = their scores) into HK_FLEET_PUBLISH/bridge_maps/<run>.vocab.json, which the page
/bridge_maps loads for its vocabulary section.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve()
sys.path.append(str(HERE.parent))

import bridge_plan  # noqa: E402

METRICS = ("coverage_test", "coverage_fit", "words_used_test", "stability", "nmi", "probe_acc")
TIERED = {"basic_communication_v1": "Basic communication"}   # hand-made lists with nested sizes (configs/vocab/)


def tiered_lists(r: dict, keys: list[str]) -> list[dict]:
    """Coverage of the tiered hand-made lists for every setting of a run fitted and tested on one dataset, computed
    as dog_bridge.py does for its own lists (clips and words mean-centred, cosine, held-out clips), from the mapped
    embeddings the runs stored."""
    import importlib.util

    import numpy as np
    import torch
    sys.path.insert(0, str(HERE.parents[1]))
    from dog_bridge import selection, store
    spec = importlib.util.spec_from_file_location("dog_bridge_script", HERE.parent / "dog_bridge.py")
    db = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(db)
    if r["fit"] != r["test"]:
        return []
    w = store.windows(r["fit"], r["window"])
    keep = db.has_call(w) if r["rows"] == "calls" else np.ones(len(w), bool)
    w = w[keep].reset_index(drop=True)
    groups = w.caller_id.where(w.caller_id.notna(), w.key).to_numpy()
    tr, _, _ = db.split_groups(groups, 0)
    held = np.setdiff1d(np.arange(len(w)), tr)
    Ys = {}
    for folder in [bridge_plan.WORK / "dog_bridge" / r["name"]] + sorted((bridge_plan.WORK / "dog_bridge").glob(r["name"] + "__*")):
        for f in sorted((folder / "Y" / r["fit"]).glob("*.npy")):
            if f.stem != "store_rows":
                Ys.setdefault(f.stem, np.load(f).astype(np.float32))
    rep_ = json.loads((bridge_plan.RUNS / r["name"] / "projection.json").read_text())
    C = store.audio(r["fit"], r["window"], r["dst"], int(rep_["dst_layer"]))[keep]
    Ys["clap"] = C / np.linalg.norm(C, axis=1, keepdims=True)
    out = []
    for name, title in TIERED.items():
        tw = pd.read_parquet(bridge_plan.WORK / "vocab" / name / "words.parquet")
        for size in sorted(tw.tier.unique()):
            item = {"id": f"{name}/{size}", "title": f"{title}, {size} words", "name": name, "size": int(size),
                    "words": tw.word[tw.tier <= size].tolist(), "metrics": {}}
            out.append(item)
        for key in keys:
            prompt, cset, y = key.split("/")
            if y not in Ys:
                continue
            T, words = store.vocab(r["vocab"], prompt, r["dst"])
            Tb, _ = store.vocab(name, prompt, r["dst"])
            mu_f, mu_t = Ys[y][tr].mean(0), Ys[y].mean(0)
            cand = store.filter_words(words, **store.CANDIDATE_SETS[cset])
            if cset == "wn_rel":
                T_rel = store.vocab(r["vocab"], "sound", r["dst"])[0]
                cand = cand[np.argsort(-(T_rel[cand] @ (mu_f / np.linalg.norm(mu_f))))[:store.RELEVANT_TOP]]
            Tc = selection.prepare(Tb, T[cand].mean(0), "cpu")
            Y = selection.prepare(Ys[y][held], mu_t, "cpu")
            for item in out:
                if item["name"] != name:
                    continue
                best, arg = (Y @ Tc[:item["size"]].T).max(1)
                share = torch.bincount(arg, minlength=item["size"]).double() / len(arg)
                item["metrics"][key] = {"coverage_test": float(best.mean()), "words_used_test": int((share >= 1e-3).sum()), "k": item["size"]}
    return out



def build(r: dict) -> dict | None:
    d = bridge_plan.RUNS / r["name"]
    if not (d / "run.json").exists():
        return None
    sel = json.loads((d / "selections.json").read_text())
    rows = list(csv.DictReader(open(d / "results.csv")))
    for extra in sorted(bridge_plan.RUNS.glob(r["name"] + "__*")):   # the same experiment rerun with further maps
        if (extra / "run.json").exists():
            more = json.loads((extra / "selections.json").read_text())
            new_y = {k.split("/")[2] for k in more} - {k.split("/")[2] for k in sel}
            sel.update({k: v for k, v in more.items() if k.split("/")[2] in new_y})
            rows += [x for x in csv.DictReader(open(extra / "results.csv")) if x["y"] in new_y]
    num = lambda x: None if x in (None, "", "nan") else float(x)
    lists, metrics = {}, {}
    for key, words in sel.items():
        prompt, cands, y, algo, k = key.split("/")
        lists.setdefault(f"{prompt}/{cands}/{y}", {})[f"{algo}/{k}"] = words
    for x in rows:
        k = f"K{int(float(x['clusters']))}" if x.get("clusters") not in (None, "", "nan") else str(int(float(x["k"])))
        name = x["algo"] if x["algo"] in ("handmade", "all_candidates") else f"{x['algo']}/{k}"
        m = {f: num(x.get(f)) for f in METRICS}
        m["k"] = int(float(x["k"]))
        metrics.setdefault(f"{x['prompt']}/{x['cands']}/{x['y']}", {})[name] = m
    keys = sorted(lists)
    hand = pd.read_parquet(bridge_plan.WORK / "vocab" / r["baseline_vocab"] / "words.parquet")
    return {"run": r["name"], "prompts": sorted({k.split("/")[0] for k in keys}), "cands": sorted({k.split("/")[1] for k in keys}),
            "ys": sorted({k.split("/")[2] for k in keys}),
            "ks": sorted({int(a.split("/")[1]) for v in lists.values() for a in v if not a.split("/")[1].startswith("K")}),
            "has_labels": any(m.get("probe_acc") is not None for v in metrics.values() for m in v.values()),
            "handmade": {"name": r["baseline_vocab"], "words": hand.word.tolist()}, "lists": lists, "metrics": metrics,
            "extra": tiered_lists(r, keys)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    os.umask(0o002)
    pub = bridge_plan.PUBLISH / "bridge_maps"
    pub.mkdir(parents=True, exist_ok=True)
    for r in bridge_plan.plan():
        if not a.all and r["name"] != a.run:
            continue
        out = build(r)
        if out is None:
            continue
        bridge_plan.write_atomic(pub / f"{r['name']}.vocab.json", json.dumps(out))
        print(f"{r['name']}: {len(out['lists'])} settings, {sum(len(v) for v in out['lists'].values())} word lists", flush=True)


if __name__ == "__main__":
    main()
