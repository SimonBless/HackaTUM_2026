"""Rebuild the candidate pools (wn, wn_freq and the audio-dependent wn_rel per run and map) and load all word lists.
Reads only; writes pools.json.gz next to this file. CPU, a few seconds per run."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ALIGN = HERE.parents[1]
sys.path.insert(0, str(ALIGN))
from dog_bridge import store  # noqa: E402

VOCAB_JSON = Path(os.path.expanduser("~/dashboard/fleet/bridge_maps/2026-11-28_bridge_dswp_wham.vocab.json"))
RUNS = {  # short name -> (run folders holding selections.json / Y, fit dataset, window)
    "whale_wham": (["2026-11-28_bridge_dswp_wham", "2026-11-28_bridge_dswp_wham__nce", "2026-11-28_bridge_dswp_wham__mlp2"],
                   "dswp", "whole"),   # the extra maps were fitted in follow-up runs of the same command
    "whale_openwhistle": (["2026-11-28_bridge_dswp_openwhistle_w2v2"], "dswp", "whole"),
    "dog": (["2026-11-28_dog-bridge"], "dogspeak", "whole"),
    "zebra_finch": (["2026-11-28_bridge_zebra_finch_perch_v2"], "zebra_finch", "whole"),
    "meerkat": (["2026-11-28_bridge_meerkat_perch_v2"], "meerkat", "whole"),
    "dolphin": (["2026-11-28_bridge_dolphinfree_perch_v2"], "dolphinfree", "10s"),
}
CONTROLS = ["whale_openwhistle", "dog", "zebra_finch", "meerkat", "dolphin"]


def split_groups(groups, seed, fractions=(0.7, 0.1, 0.2)):   # copy of scripts/dog_bridge.py
    uniq = np.unique(groups)
    uniq = uniq[np.random.default_rng(seed).permutation(len(uniq))]
    a, b = int(fractions[0] * len(uniq)), int((fractions[0] + fractions[1]) * len(uniq))
    parts = [set(uniq[:a]), set(uniq[a:b]), set(uniq[b:])]
    return [np.flatnonzero(np.fromiter((g in p for g in groups), bool, len(groups))) for p in parts]


def load_lists(verbose=False):
    """run -> {"prompt/cands/map/method/size": [words]}; the whale run from the dashboard's vocab.json (all its maps).
    Also returns the hand-written list and the sha256 of vocab.json (the file was regenerated during the audit)."""
    out = {}
    raw = VOCAB_JSON.read_bytes()
    v = json.loads(raw)
    out["whale_wham"] = {f"{tag}/{ms}": w for tag, d in v["lists"].items() for ms, w in d.items()}
    for name, (folders, _, _) in RUNS.items():
        sel = {}
        for f in folders:   # the first folder wins: follow-up runs repeat the `clap` lists
            for k, w in json.loads((ALIGN / "runs" / f / "selections.json").read_text()).items():
                sel.setdefault(k, w)
        if name == "whale_wham":   # the dashboard file must be the runs' own selections
            diff = [k for k in sel if k in out[name] and sel[k] != out[name][k]]
            if verbose:
                print(f"vocab.json: {len(out[name])} lists, maps {v['ys']}; {len(diff)} differ from selections.json, "
                      f"{len(set(out[name]) - set(sel))} only in vocab.json, {len(set(sel) - set(out[name]))} only in selections")
        else:
            out[name] = sel
    return out, v["handmade"]["words"], hashlib.sha256(raw).hexdigest()


def main():
    words = pd.read_parquet(store.WORK / "vocab/wordnet/words.parquet")
    allw = words.word.to_numpy()
    wn = store.filter_words(words, **store.CANDIDATE_SETS["wn"])
    wn_freq = store.filter_words(words, **store.CANDIDATE_SETS["wn_freq"])
    T_rel = np.load(store.WORK / "vocab/wordnet/sound/larger_clap_general.npy")[wn]
    lists, handmade, sha = load_lists(verbose=True)
    pools = {"vocab_json_sha256": sha, "wn": allw[wn].tolist(), "wn_freq": allw[wn_freq].tolist(), "wn_rel": {}, "wn_rel_check": {},
             "rank_to_mean_clap": {}}   # rank of every wn word by closeness to the mean CLAP audio embedding (0 = closest)
    for name, (folders, ds, win) in RUNS.items():
        w = store.windows(ds, win)
        rows = np.load(store.WORK / "dog_bridge" / folders[0] / "Y" / ds / "store_rows.npy")
        wf = w.iloc[rows].reset_index(drop=True)
        groups = wf.caller_id.where(wf.caller_id.notna(), wf.key).to_numpy()
        tr = split_groups(groups, 0)[0]
        last = int(store.audio_meta(ds, win, "larger_clap_general")["last_layer"])
        C = store.audio(ds, win, "larger_clap_general", last)[rows]
        Y = {"clap": C / np.linalg.norm(C, axis=1, keepdims=True)}
        for f in folders:
            for p in sorted((store.WORK / "dog_bridge" / f / "Y" / ds).glob("*.npy")):
                if p.stem != "store_rows":
                    Y[p.stem] = np.load(p).astype(np.float32)
        pools["wn_rel"][name], pools["wn_rel_check"][name] = {}, {}
        for m, Yf in Y.items():
            mu = Yf[tr].astype(np.float64).mean(0)
            rel = T_rel @ (mu / np.linalg.norm(mu))
            order = np.argsort(-rel)
            pool = allw[wn][order[:store.RELEVANT_TOP]].tolist()
            if m == "clap":
                rank = np.empty(len(order), int)
                rank[order] = np.arange(len(order))
                pools["rank_to_mean_clap"][name] = rank.tolist()
            # check: every word any list took from this wn_rel pool must be in the rebuilt pool
            used = {x for k, l in lists[name].items() if k.split("/")[1] == "wn_rel" and k.split("/")[2] == m for x in l}
            miss = used - set(pool)
            pools["wn_rel"][name][m] = pool
            pools["wn_rel_check"][name][m] = {"n_train_rows": int(len(tr)), "used_words": len(used), "missing": sorted(miss),
                                              "margin": float(rel[order[store.RELEVANT_TOP - 1]] - rel[order[store.RELEVANT_TOP]])}
            print(f"{name:18s} {m:12s} train rows {len(tr):6d}  words used from wn_rel {len(used):4d}  not in rebuilt pool {len(miss)}")
    import gzip
    gzip.open(HERE / "pools.json.gz", "wt").write(json.dumps(pools))


if __name__ == "__main__":
    main()
