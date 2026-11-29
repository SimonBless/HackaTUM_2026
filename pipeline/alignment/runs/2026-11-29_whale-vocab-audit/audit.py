"""Audit of the sperm-whale word vocabularies: are relevant words selected more often than the pool's base rate, and
is anything whale-specific? Needs pools.json (run pools.py first). Writes CSV tables and summary.json here.

    PY=~/miniconda3/envs/hk-text/bin/python; $PY -s pools.py && $PY -s audit.py

The relevance criteria are in criteria.py and were fixed before the lists were read; nothing here changes them.
"""
import gzip
import hashlib
import itertools
import json
import os
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import criteria as cr
from pools import ALIGN, CONTROLS, load_lists

warnings.filterwarnings("ignore")
os.umask(0o002)
HERE = Path(__file__).resolve().parent
ALL = cr.PRIMARY + cr.CONTRAST
BASE = list(cr.CATEGORIES)
REL = BASE[:6]
ANIMALS = ["dog", "zebra_finch", "meerkat", "dolphin"]          # other species (whale_openwhistle = same audio)
BRIEF_MAPS = ["clap", "ridge", "rrr32", "rrr128", "procrustes", "mlp", "res_nce", "res_nce_only"]
jac = lambda a, b: len(set(a) & set(b)) / max(1, len(set(a) | set(b)))


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def agg(g):
    e = g.expected.sum()
    return pd.Series({"lists": len(g), "hits": g.hits.sum(), "expected": e, "ratio": g.hits.sum() / e if e else np.nan,
                      "mean_share": g.share.mean(), "mean_base_rate": g.base_rate.mean(), "mean_z": g.z.mean(),
                      "lists_p05": int((g.p < 0.05).sum()), "lists_bh05": int((g.q_bh < 0.05).sum()),
                      "lists_bonf05": int((g.p_bonf < 0.05).sum()), "lists_zero_hits": int((g.hits == 0).sum())})


def main():
    pools = json.loads(gzip.open(HERE / "pools.json.gz", "rt").read())
    lists, handmade, sha = load_lists(verbose=True)
    assert sha == pools["vocab_json_sha256"], "vocab.json changed since pools.py ran: rerun pools.py"
    table = cr.build()
    cat_cache = {}

    def cats(w):
        if w not in cat_cache:
            c = cr.categories_of(w, table)
            for s, members in cr.SUPER.items():
                if c & set(members):
                    c.add(s)
            cat_cache[w] = c
        return cat_cache[w]

    wn_set = pools["wn"]
    wf = set(pools["wn_freq"])
    bad = dup = 0   # every list must be a duplicate-free subset of its pool, or the hypergeometric test is wrong
    for run, L_ in lists.items():
        for key, wl in L_.items():
            p_, c_, m_ = key.split("/")[:3]
            if p_ in ("word", "sound"):
                pool = set(pools[c_] if c_ != "wn_rel" else pools["wn_rel"][run][m_])
                bad += len(set(wl) - pool)
                dup += len(wl) - len(set(wl))
    print(f"sanity: {bad} list words outside their pool, {dup} duplicated words inside a list")
    assert bad == 0 and dup == 0

    # ------------------------------------------------------------------ 1. base rates of the pools
    def pool_table(single):
        keep = (lambda w: " " not in w) if single else (lambda w: True)
        out = {}
        todo = [("wn", "-", "-", pools["wn"]), ("wn_freq", "-", "-", pools["wn_freq"])] + [
            ("wn_rel", run, m, p) for run, d in pools["wn_rel"].items() for m, p in d.items()]
        for cands, run, m, p in todo:
            p = [w for w in p if keep(w)]
            out[(cands, run, m)] = (len(p), Counter(c for w in p for c in cats(w)))
        return out

    pool_stats = {False: pool_table(False), True: pool_table(True)}
    rows = []
    for single in (False, True):
        N0, K0 = pool_stats[single][("wn", "-", "-")]
        for (cands, run, m), (N, K) in pool_stats[single].items():
            for c in ALL:
                r = {"variant": "single_token" if single else "all", "pool": cands, "run": run, "map": m, "category": c,
                     "pool_size": N, "n_category": K[c], "rate": K[c] / N}
                if cands == "wn_rel":   # the pool is itself a draw of 2000 from wn, made with the audio
                    r["rate_wn"] = K0[c] / N0
                    r["ratio_vs_wn"] = r["rate"] / r["rate_wn"] if K0[c] else np.nan
                    r["p_vs_wn"] = stats.hypergeom.sf(K[c] - 1, N0, K0[c], N)
                rows.append(r)
    pd.DataFrame(rows).to_csv(HERE / "pool_base_rates.csv", index=False)
    ranks = pools["rank_to_mean_clap"]
    lexrows = []
    for i, w in enumerate(wn_set):
        if cats(w) & set(BASE):
            r = {"word": w, "categories": " ".join(sorted(cats(w) & set(BASE))), "in_wn_freq": w in wf}
            r.update({f"rank_to_mean_{run}": ranks[run][i] for run in ranks if run != "whale_openwhistle"})
            lexrows.append(r)
    pd.DataFrame(lexrows).sort_values("rank_to_mean_whale_wham").to_csv(HERE / "lexicon_in_pool.csv", index=False)

    # ------------------------------------------------------------------ 2. one test per list and category
    def test_lists(single):
        keep = (lambda w: " " not in w) if single else (lambda w: True)
        ps, rows = pool_stats[single], []
        for run, L in lists.items():
            for key, wl in L.items():
                prompt, cands, m, method, size = key.split("/")
                if prompt not in ("word", "sound"):
                    continue
                N, K = ps[(cands, run if cands == "wn_rel" else "-", m if cands == "wn_rel" else "-")]
                wl = [w for w in wl if keep(w)]
                n = len(wl)
                hits = defaultdict(list)
                for w in wl:
                    for c in cats(w):
                        hits[c].append(w)
                for c in ALL:
                    x, k = len(hits[c]), K[c]
                    e = n * k / N
                    sd = np.sqrt(n * (k / N) * (1 - k / N) * (N - n) / (N - 1)) if n else 0
                    rows.append({"run": run, "key": key, "prompt": prompt, "cands": cands, "map": m, "method": method,
                                 "size": size, "n": n, "category": c, "hits": x, "expected": e,
                                 "ratio": x / e if e else np.nan, "z": (x - e) / sd if sd else 0.0,
                                 "share": x / n if n else 0.0, "base_rate": k / N,
                                 "p": stats.hypergeom.sf(x - 1, N, k, n) if n else 1.0,
                                 "words": " ".join(w.replace(" ", "_") for w in hits[c])})
        T = pd.DataFrame(rows)
        T["primary"] = T.category.isin(cr.PRIMARY)
        T["q_bh"], T["p_bonf"] = np.nan, np.nan
        for run in T.run.unique():   # family: all lists of one run x the 10 primary tests (contrasts: their own family)
            for prim in (True, False):
                i = (T.run == run) & (T.primary == prim)
                T.loc[i, "q_bh"] = bh(T.loc[i, "p"])
                T.loc[i, "p_bonf"] = np.minimum(T.loc[i, "p"] * i.sum(), 1)
        return T

    T = test_lists(False)
    T1 = test_lists(True)
    W = T[T.run == "whale_wham"]
    W.drop(columns=["run"]).to_csv(HERE / "config_tests_whale.csv", index=False)
    T[T.run != "whale_wham"].drop(columns=["key", "words", "primary"]).to_csv(
        HERE / "config_tests_controls.csv.gz", index=False, float_format="%.5g")
    by_cat = pd.concat([T.groupby(["run", "category"], sort=False).apply(agg).reset_index().assign(variant="all"),
                        T1.groupby(["run", "category"], sort=False).apply(agg).reset_index().assign(variant="single_token"),
                        W[W["map"].isin(BRIEF_MAPS)].groupby(["run", "category"], sort=False).apply(agg).reset_index()
                        .assign(variant="all, only the 8 maps of the brief")])
    by_cat.to_csv(HERE / "summary_by_run_category.csv", index=False)
    frames = []
    Wx = W.assign(method_size=W.method + "/" + W["size"], prompt_cands=W.prompt + "/" + W.cands)
    for f in ["prompt", "cands", "prompt_cands", "map", "method", "size", "method_size"]:
        g = Wx.groupby([f, "category"], sort=False).apply(agg).reset_index().rename(columns={f: "level"})
        g.insert(0, "factor", f)
        frames.append(g)
    pd.concat(frames).to_csv(HERE / "whale_factor_summary.csv", index=False)

    # how few words carry the hits
    rows = []
    for run in T.run.unique():
        for c in BASE:
            cnt = Counter(w for s in T[(T.run == run) & (T.category == c)].words for w in s.split())
            tot = sum(cnt.values())
            rows.append({"run": run, "category": c, "hits": tot, "distinct_words": len(cnt),
                         "share_of_hits_top5_words": sum(n for _, n in cnt.most_common(5)) / tot if tot else np.nan,
                         "top_words": ", ".join(f"{w}:{n}" for w, n in cnt.most_common(25))})
    pd.DataFrame(rows).to_csv(HERE / "hit_words_by_category.csv", index=False)

    # best lists per primary category
    best = W[W.primary].sort_values("p").groupby("category", sort=False).head(12)
    best[["category", "key", "n", "hits", "expected", "ratio", "p", "q_bh", "p_bonf", "words"]].sort_values(
        ["category", "p"]).to_csv(HERE / "best_configurations.csv", index=False)

    # are the factor differences real? blocked rank tests on z (blocks = all other factors). Lists share words, so
    # the blocks are not independent and these p-values are optimistic.
    rows = []
    facs = ["prompt", "cands", "map", "method_size"]
    for c in ALL:
        d = Wx[Wx.category == c]
        for f in facs:
            piv = d.pivot_table(index=[x for x in facs if x != f], columns=f, values="z").dropna()
            if piv.shape[1] == 2:
                diff = piv.iloc[:, 0] - piv.iloc[:, 1]
                p, test = (stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0), "wilcoxon"
            else:
                p, test = stats.friedmanchisquare(*[piv[col] for col in piv]).pvalue, "friedman"
            m = piv.mean()
            rows.append({"category": c, "factor": f, "test": test, "blocks": len(piv), "p": p, "best_level": m.idxmax(),
                         "best_mean_z": m.max(), "worst_level": m.idxmin(), "worst_mean_z": m.min(),
                         "sd_of_level_means": m.std()})
    pd.DataFrame(rows).to_csv(HERE / "whale_factor_tests.csv", index=False)

    # how fragile is "which level is best"? drop the three most frequent hit words of a category and look again
    def pool_members(cands, m):
        return pools[cands] if cands != "wn_rel" else pools["wn_rel"]["whale_wham"][m]

    rows = []
    for c in ALL:
        d = Wx[Wx.category == c].copy()
        cnt = Counter(w for s_ in d.words for w in s_.split())
        drop = {w.replace("_", " ") for w, _ in cnt.most_common(3)}
        in_pool = {(cands, m): len(drop & set(pool_members(cands, m))) for cands, m in set(zip(d.cands, d["map"]))}
        d["hits2"] = [h - len(drop & {w.replace("_", " ") for w in s_.split()}) for h, s_ in zip(d.hits, d.words)]
        N_ = {(cands, m): len(pool_members(cands, m)) for cands, m in in_pool}
        d["exp2"] = [e - n * in_pool[(cd, m)] / N_[(cd, m)] for e, n, cd, m in zip(d.expected, d.n, d.cands, d["map"])]
        for f in ["prompt", "cands", "prompt_cands", "map", "method", "method_size"]:
            g = d.groupby(f)[["hits", "expected", "hits2", "exp2"]].sum()
            r1, r2 = (g.hits / g.expected).sort_values(ascending=False), (g.hits2 / g.exp2).sort_values(ascending=False)
            rows.append({"category": c, "factor": f, "best_level": r1.index[0], "ratio_best": r1.iloc[0],
                         "worst_level": r1.index[-1], "ratio_worst": r1.iloc[-1], "dropped_words": ", ".join(sorted(drop)),
                         "best_level_after_drop": r2.index[0], "ratio_best_after_drop": r2.iloc[0],
                         "ratio_of_original_best_after_drop": r2[r1.index[0]], "ratio_overall_after_drop": g.hits2.sum() / g.exp2.sum(),
                         "rank_correlation_of_levels": stats.spearmanr(r1.sort_index(), r2.sort_index())[0]})
    pd.DataFrame(rows).to_csv(HERE / "whale_factor_stability.csv", index=False, float_format="%.4g")
    rows = []   # the same clips through another audio model: does the pattern over configurations repeat?
    for c in ALL:
        a = T[(T.run == "whale_wham") & (T.category == c)].set_index("key")
        b = T[(T.run == "whale_openwhistle") & (T.category == c)].set_index("key")
        k = [x for x in b.index if x in a.index]
        for label, kk in (("all maps", k), ("maps other than clap", [x for x in k if x.split("/")[2] != "clap"])):
            rows.append({"category": c, "lists": label, "n": len(kk), "pearson_share": np.corrcoef(a.loc[kk, "share"], b.loc[kk, "share"])[0, 1],
                         "pearson_z": np.corrcoef(a.loc[kk, "z"], b.loc[kk, "z"])[0, 1]})
    pd.DataFrame(rows).to_csv(HERE / "replication_openwhistle.csv", index=False, float_format="%.4g")

    # union of everything selected from one pool (prompt x pool x map): fewer, more powerful tests
    rows = []
    for run, L in lists.items():
        U = defaultdict(set)
        for key, wl in L.items():
            p_, c_, m_ = key.split("/")[:3]
            if p_ in ("word", "sound"):
                U[(p_, c_, m_)] |= set(wl)
        for (p_, c_, m_), u in U.items():
            N, K = pool_stats[False][(c_, run if c_ == "wn_rel" else "-", m_ if c_ == "wn_rel" else "-")]
            for c in ALL:
                x = sum(c in cats(w) for w in u)
                rows.append({"run": run, "prompt": p_, "cands": c_, "map": m_, "category": c, "n_union": len(u), "hits": x,
                             "expected": len(u) * K[c] / N, "ratio": x / (len(u) * K[c] / N) if K[c] else np.nan,
                             "p": stats.hypergeom.sf(x - 1, N, K[c], len(u))})
    U = pd.DataFrame(rows)
    U["primary"] = U.category.isin(cr.PRIMARY)
    U["q_bh"] = np.nan
    for run in U.run.unique():
        for prim in (True, False):
            i = (U.run == run) & (U.primary == prim)
            U.loc[i, "q_bh"] = bh(U.loc[i, "p"])
    U.to_csv(HERE / "union_tests.csv", index=False)

    # ------------------------------------------------------------------ 3. whale against the controls
    keys = sorted(set(lists["whale_wham"]).intersection(*[set(lists[c]) for c in CONTROLS]))
    Tm = T[T.key.isin(keys)]
    rows = []
    for c in ALL:
        a = Tm[(Tm.run == "whale_wham") & (Tm.category == c)].set_index("key")
        for ctl in CONTROLS:
            b = Tm[(Tm.run == ctl) & (Tm.category == c)].set_index("key").loc[a.index]
            for val in ("share", "z"):
                d = (a[val] - b[val]).to_numpy()
                rows.append({"category": c, "control": ctl, "value": val, "matched_lists": len(d),
                             "whale_mean": a[val].mean(), "control_mean": b[val].mean(), "mean_diff": d.mean(),
                             "whale_higher": int((d > 0).sum()), "control_higher": int((d < 0).sum()), "tied": int((d == 0).sum()),
                             "wilcoxon_p": stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0})
    pd.DataFrame(rows).to_csv(HERE / "whale_vs_controls_enrichment.csv", index=False)

    runs = ["whale_wham"] + CONTROLS
    rows = []
    for k in keys:
        prompt, cands, m, method, size = k.split("/")
        r = {"key": k, "prompt": prompt, "cands": cands, "map": m, "method": method, "size": size}
        for a, b in itertools.combinations(runs, 2):
            r[f"jaccard|{a}|{b}"] = jac(lists[a][k], lists[b][k])
        wl = set(lists["whale_wham"][k])
        r["n_whale"] = len(wl)
        r["whale_in_any_other_animal"] = len(wl & set().union(*[lists[c][k] for c in ANIMALS])) / len(wl)
        r["whale_in_dolphin"] = len(wl & set(lists["dolphin"][k])) / len(wl)
        r["whale_in_openwhistle"] = len(wl & set(lists["whale_openwhistle"][k])) / len(wl)
        if cands != "wn_rel":   # two random lists of this size from the same pool
            r["chance_jaccard"] = (len(wl) / len(pools[cands])) / (2 - len(wl) / len(pools[cands]))
        rows.append(r)
    O = pd.DataFrame(rows)
    O.to_csv(HERE / "overlap_matched.csv", index=False, float_format="%.4g")
    cols = [c for c in O if c.startswith("jaccard|")] + ["whale_in_any_other_animal", "whale_in_dolphin",
                                                         "whale_in_openwhistle", "chance_jaccard"]
    summ = [O[cols].mean().rename("all")]
    for f in ["cands", "prompt", "map", "method"]:
        for lv, g in O.groupby(f):
            summ.append(g[cols].mean().rename(f"{f}={lv}"))
    pd.DataFrame(summ).T.to_csv(HERE / "overlap_summary.csv")
    rows = []   # overlap of the audio-dependent wn_rel pools themselves
    for a, b in itertools.combinations(runs, 2):
        rows.append({"what": "clap map, between runs", "a": a, "b": b,
                     "shared_of_2000": len(set(pools["wn_rel"][a]["clap"]) & set(pools["wn_rel"][b]["clap"]))})
    for a, b in itertools.combinations(sorted(pools["wn_rel"]["whale_wham"]), 2):
        rows.append({"what": "whale_wham, between maps", "a": a, "b": b,
                     "shared_of_2000": len(set(pools["wn_rel"]["whale_wham"][a]) & set(pools["wn_rel"]["whale_wham"][b]))})
    pd.DataFrame(rows).to_csv(HERE / "wn_rel_pool_overlap.csv", index=False)

    # how redundant are the whale configurations (mean Jaccard of matched lists), and the rerun noise
    L = lists["whale_wham"]
    rows = []
    for pos, name in ((0, "prompt"), (1, "cands"), (2, "map"), (3, "method")):
        levels = sorted({k.split("/")[pos] for k in L})
        for a, b in itertools.combinations(levels, 2):
            v = []
            for k in L:
                p = k.split("/")
                if p[pos] == a:
                    k2 = "/".join(p[:pos] + [b] + p[pos + 1:])
                    if k2 in L:
                        v.append(jac(L[k], L[k2]))
            if v:
                rows.append({"factor": name, "a": a, "b": b, "pairs": len(v), "mean_jaccard": np.mean(v)})
    rerun = json.loads((ALIGN / "runs/2026-11-28_bridge_dswp_wham__nce/selections.json").read_text())
    for meth in sorted({k.split("/")[3] for k in L}):
        v = [jac(L[k], rerun[k]) for k in rerun if "/clap/" in k and k.split("/")[3] == meth]
        rows.append({"factor": "rerun of the same clap configuration (other device)", "a": meth, "b": meth,
                     "pairs": len(v), "mean_jaccard": np.mean(v)})
    pd.DataFrame(rows).to_csv(HERE / "whale_redundancy.csv", index=False, float_format="%.4g")

    # is a list more than "the words nearest to the mean clip"? share of each wn / wn_freq list inside the 2000 wn
    # words closest to the mean CLAP audio embedding (ranked with the `sound` prompt, as wn_rel is)
    rank = dict(zip(wn_set, pools["rank_to_mean_clap"]["whale_wham"]))
    rows = []
    for k, wl in L.items():
        prompt, cands, m, method, size = k.split("/")
        if cands != "wn_rel":
            pool = pools[cands]
            rows.append({"key": k, "prompt": prompt, "cands": cands, "map": m, "method": method, "size": size,
                         "share_in_top2000": np.mean([rank[w] < 2000 for w in wl]),
                         "pool_share_in_top2000": np.mean([rank[w] < 2000 for w in pool]),
                         "median_rank": float(np.median([rank[w] for w in wl]))})
    N2 = pd.DataFrame(rows)
    N2.to_csv(HERE / "nearest_to_mean.csv", index=False, float_format="%.4g")

    # ------------------------------------------------------------------ 4. word frequencies
    freq = {run: Counter(w for k in keys for w in set(lists[run][k])) for run in runs}
    allfreq, percell = Counter(), defaultdict(set)
    for k, wl in L.items():
        allfreq.update(set(wl))
        for w in wl:
            percell[w].add("/".join(k.split("/")[:3]))
    rows = []
    for w in allfreq:
        r = {"word": w, "categories": " ".join(sorted(cats(w) & set(BASE))), "in_wn_freq": w in wf,
             "rank_to_mean_whale": rank[w], "whale_all_lists": allfreq[w] / len(L), "whale_cells": len(percell[w])}
        for run in runs:
            r[f"f_{run}"] = freq[run][w] / len(keys)
        r["f_other_animals_max"] = max(r[f"f_{a}"] for a in ANIMALS)
        r["f_other_animals_mean"] = float(np.mean([r[f"f_{a}"] for a in ANIMALS]))
        r["f_land_animals_max"] = max(r[f"f_{a}"] for a in ANIMALS[:3])
        rows.append(r)
    F = pd.DataFrame(rows).sort_values("whale_all_lists", ascending=False)
    # among words the whale lists use often (>= 2 % of the matched lists): specific or shared?
    F["kind"] = ""
    often = F.f_whale_wham >= 0.02
    F.loc[often, "kind"] = np.where(F[often].f_other_animals_max < F[often].f_whale_wham / 5, "whale_only",
                                    np.where(F[often].f_land_animals_max < F[often].f_whale_wham / 5, "whale_and_dolphin",
                                             "also_land_animals"))
    F["relevant"] = F.categories.apply(lambda s: bool(set(str(s).split()) & set(REL)))
    F.to_csv(HERE / "word_frequency.csv", index=False, float_format="%.4g")

    Wp = W[W.primary]
    Wb = Wp[Wp["map"].isin(BRIEF_MAPS)]
    summary = {
        "criteria_sha256": hashlib.sha256((HERE / "criteria.py").read_bytes()).hexdigest(),
        "vocab_json_sha256": sha,
        "whale_lists": len(L), "whale_maps": sorted({k.split("/")[2] for k in L}), "matched_keys_with_controls": len(keys),
        "whale_primary_tests": len(Wp), "whale_primary_p05": int((Wp.p < 0.05).sum()),
        "whale_primary_bh05": int((Wp.q_bh < 0.05).sum()), "whale_primary_bonf05": int((Wp.p_bonf < 0.05).sum()),
        "whale_lists_with_any_primary_bh05": int(Wp[Wp.q_bh < 0.05].key.nunique()),
        "whale_lists_with_any_primary_bonf05": int(Wp[Wp.p_bonf < 0.05].key.nunique()),
        "whale_bh05_by_category": {c: int((Wp[Wp.category == c].q_bh < 0.05).sum()) for c in cr.PRIMARY},
        "whale_bonf05_by_category": {c: int((Wp[Wp.category == c].p_bonf < 0.05).sum()) for c in cr.PRIMARY},
        "brief_8_maps": {"lists": int(Wb.key.nunique()), "bh05_by_category": {c: int((Wb[Wb.category == c].q_bh < 0.05).sum())
                                                                               for c in cr.PRIMARY}},
        "distinct_words_whale": len(allfreq),
        "frequent_words_by_kind": {k: int(v) for k, v in F[often].kind.value_counts().items()},
        "frequent_relevant_by_kind": {k: f"{int(g.relevant.sum())}/{len(g)}" for k, g in F[often].groupby("kind")},
        "mean_share_of_list_relevant_ANY": float(Wp[Wp.category == "ANY"].share.mean()),
        "nearest_to_mean_share_in_top2000": {f"{a}/{b}": float(g.share_in_top2000.mean()) for (a, b), g in N2.groupby(["prompt", "cands"])},
        "nearest_to_mean_pool_share": {c: float(g.pool_share_in_top2000.mean()) for c, g in N2.groupby("cands")},
        "handmade_n": len(handmade), "handmade_in_wn": sum(w in set(wn_set) for w in handmade),
        "handmade_category_share": {c: float(np.mean([c in cats(w) for w in handmade])) for c in ALL},
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
