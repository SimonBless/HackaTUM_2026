"""Tables for the bridge methods (identity / pivot / pseudo_procrustes) and the label-free selection check.

    python -I deprecated/scripts/summarize_pivot.py [--results results] [--out results/summary/pivot.md]

Per dataset x text set: the CLAP zero-shot baseline (identity, raw and centred) and, per audio encoder (+ layer),
every pivot / pseudo_procrustes variant (acc, top-3, p against the rotation and shuffled-text nulls; mean over
seeds, max p). ``*`` = beats the better identity baseline of the same dataset / text set. Then the Spearman
correlation, across seeds of one geowarp / cluster_qap configuration and pooled, between each label-free objective
in ``fit_info.unsup`` and the accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BRIDGE = ("identity", "pivot", "pseudo_procrustes")
SHORT = {"pseudo_frac": None, "text_corpus": None, "pseudo_center": "c", "center": "c", "whiten": "w",
         "pca_dim_x": "pca", "self_train": "st"}


def variant(r: dict) -> str:
    p = dict(r.get("params") or {})
    if r["method"] in ("identity", "pivot"):  # the effective setting (the default changed from false to true)
        p.pop("center", None)
        if (r.get("fit_info") or {}).get("center"):
            p["center"] = True
    bits = []
    for k, v in sorted(p.items()):
        s = SHORT.get(k, k)
        if s is None or v is False:
            continue
        bits.append(s if v is True else f"{s}{v}")
    if r.get("text_pivot"):
        bits.append("+qwenT")
    tgt = {"larger_clap_general": "clapT", "qwen3-emb-4b": "qwen4bT"}.get(r["text_encoder"], r["text_encoder"])
    name = {"identity": "zs", "pivot": "pivot", "pseudo_procrustes": "pseudo"}[r["method"]]
    if r["method"] == "pseudo_procrustes":
        name += "->" + tgt
    return name + ("[" + ",".join(bits) + "]" if bits else "")


def load(res_dir: Path) -> pd.DataFrame:
    rows = []
    for f in res_dir.glob("*.json"):
        try:
            r = json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            continue
        if "metrics" not in r or r.get("split") != "fit":
            continue
        for lv, m in r["metrics"].items():
            rows.append({"dataset": r["dataset"], "text_set": r["text_set"], "level": lv, "method": r["method"],
                         "audio": f"{r['audio_encoder']}@L{r['layer']}", "variant": variant(r)
                         if r["method"] in BRIDGE else r["method"], "seed": r["seed"], "acc": m["acc"],
                         "top3": m["acc_top3"], "chance": m["chance"], "p_rot": m["p_value"],
                         "p_shuf": m["p_shuffled_acc"], "n_null": m.get("n_null"), "tag": r.get("tag"),
                         "text_encoder": r["text_encoder"], "params": json.dumps(r.get("params"), sort_keys=True),
                         "pseudo_acc": r["fit_info"].get("pseudo_label_acc"),
                         **{f"u_{k}": v for k, v in (r["fit_info"].get("unsup") or {}).items() if k != "error"}})
    return pd.DataFrame(rows)


def bridge_tables(df: pd.DataFrame) -> list[str]:
    df = df[df.method.isin(BRIDGE)]
    keys = ["dataset", "text_set", "level", "audio", "variant"]
    # a config re-run with more nulls / seeds (phase 2) replaces its screening run
    df = df[df.n_null == df.groupby(keys).n_null.transform("max")]
    g = df.groupby(["dataset", "text_set", "level", "audio", "variant"]).agg(
        acc=("acc", "mean"), top3=("top3", "mean"), p_rot=("p_rot", "max"), p_shuf=("p_shuf", "max"),
        seeds=("seed", "nunique"), n_null=("n_null", "max"), chance=("chance", "first"),
        pseudo_acc=("pseudo_acc", "mean")).reset_index()
    out = []
    for (ds, ts, lv), t in g.groupby(["dataset", "text_set", "level"], sort=False):
        zs = t[t.variant.str.startswith("zs")]
        base = zs.acc.max() if len(zs) else np.nan
        out.append(f"\n### {ds} / {ts} ({lv}, chance {t.chance.iloc[0]:.3f}, CLAP zero-shot best {base:.3f})\n")
        out.append("| audio | variant | acc | top-3 | p_rot | p_shuf | seeds | nulls | pseudo-label acc |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for _, r in t.sort_values(["audio", "acc"], ascending=[True, False]).iterrows():
            star = " *" if r.acc > base + 1e-9 and not r.variant.startswith("zs") else ""
            pa = "" if pd.isna(r.pseudo_acc) else f"{r.pseudo_acc:.3f}"
            out.append(f"| {r.audio} | {r.variant} | {r.acc:.3f}{star} | {r.top3:.3f} | {r.p_rot:.3f} | "
                       f"{r.p_shuf:.3f} | {r.seeds} | {r.n_null} | {pa} |")
    return out


def compact_table(df: pd.DataFrame) -> list[str]:
    """One row per dataset / text set / audio encoder: CLAP zero-shot, best pivot, best pseudo (acc / top-3 / max p
    over both nulls / seeds, variant). Picking the best variant uses labels: it is a screen, not a frozen result."""
    df = df[df.method.isin(BRIDGE)]
    keys = ["dataset", "text_set", "level", "audio", "variant"]
    df = df[df.n_null == df.groupby(keys).n_null.transform("max")]
    g = df.groupby(keys).agg(acc=("acc", "mean"), top3=("top3", "mean"), p=("p_rot", "max"),
                             ps=("p_shuf", "max"), seeds=("seed", "nunique"), method=("method", "first"),
                             chance=("chance", "first")).reset_index()
    g["p"] = g[["p", "ps"]].max(axis=1)

    def cell(t):
        if t.empty:
            return "-"
        r = t.loc[t.acc.idxmax()]
        return f"{r.acc:.3f} / {r.top3:.3f} / p{r.p:.3f} / {r.seeds}s `{r.variant}`"

    out = ["\n## Best variant per encoder (acc / top-3 / max p over both nulls / seeds)\n",
           "| dataset | text set | chance | CLAP zs (raw) | CLAP zs (centred) | audio | best pivot | best pseudo |",
           "|---|---|---|---|---|---|---|---|"]
    for (ds, ts, lv), t in g.groupby(["dataset", "text_set", "level"], sort=False):
        zs = t[t.method == "identity"]
        raw = zs[zs.variant == "zs"]
        cen = zs[zs.variant == "zs[c]"]
        f = (lambda x: f"{x.acc.iloc[0]:.3f} / {x.top3.iloc[0]:.3f} / p{x.p.iloc[0]:.3f}" if len(x) else "-")
        for audio, ta in t[t.method != "identity"].groupby("audio"):
            out.append(f"| {ds} | {ts} | {t.chance.iloc[0]:.3f} | {f(raw)} | {f(cen)} | {audio} | "
                       f"{cell(ta[ta.method == 'pivot'])} | {cell(ta[ta.method == 'pseudo_procrustes'])} |")
    return out


def selection_table(df: pd.DataFrame) -> list[str]:
    from scipy.stats import spearmanr

    df = df[df.method.isin(("geowarp", "cluster_qap"))]
    ucols = [c for c in df.columns if c.startswith("u_")]
    if ucols:
        df = df[df[ucols].notna().any(axis=1)]  # runs from before fit_info.unsup existed
    if df.empty or not ucols:
        return []
    out = ["\n## Label-free objective vs accuracy (Spearman over seeds; ot/gw costs: lower = better, so a useful",
           "objective has rho < 0 for costs and rho > 0 for mean_nn / mutual_knn)\n",
           "| dataset | audio | text | method | seeds | acc range | " + " | ".join(c[2:] for c in ucols) + " |",
           "|---|---|---|---|---|---|" + "---|" * len(ucols)]
    pooled = []
    for key, t in df.groupby(["dataset", "audio", "text_encoder", "method", "text_set", "level", "params"]):
        if t.seed.nunique() < 3:
            continue
        cells = []
        for c in ucols:
            ok = t[c].notna()
            rho = spearmanr(t[c][ok], t.acc[ok]).statistic if ok.sum() >= 3 and t[c][ok].nunique() > 1 else np.nan
            cells.append("" if np.isnan(rho) else f"{rho:+.2f}")
        z = t.copy()
        for c in ucols + ["acc"]:
            z[c] = (z[c] - z[c].mean()) / (z[c].std() + 1e-12)
        pooled.append(z)
        out.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {t.seed.nunique()} | "
                   f"{t.acc.min():.3f}-{t.acc.max():.3f} | " + " | ".join(cells) + " |")
    if pooled:
        z = pd.concat(pooled)
        cells = []
        for c in ucols:
            ok = z[c].notna()
            cells.append(f"{spearmanr(z[c][ok], z.acc[ok]).statistic:+.2f}" if ok.sum() >= 3 else "")
        out.append(f"| pooled (within-config z-scores) | | | | {len(z)} | | " + " | ".join(cells) + " |")
    return out


def bridge_selection_table(df: pd.DataFrame) -> list[str]:
    """Label-free selection among the bridge variants: per dataset x text set, Spearman between each objective in
    ``fit_info.unsup`` and the accuracy across all pivot / pseudo variants and encoders (seed-0 screen runs), and
    the accuracy of the variant each objective would pick vs the best and the median variant."""
    from scipy.stats import spearmanr

    df = df[df.method.isin(("pivot", "pseudo_procrustes")) & (df.n_null == 20) & (df.seed == 0)]
    ucols = [c for c in ("u_mean_nn", "u_mutual_knn", "u_ot_cost", "u_gw_cost", "u_group_entropy") if c in df]
    if df.empty or not ucols:
        return []
    sign = {"u_ot_cost": -1, "u_gw_cost": -1}  # costs: lower = better
    out = ["\n## Label-free selection among bridge variants (seed-0 screen; per dataset x text set)\n",
           "rho = Spearman(objective oriented so that higher = better, accuracy) over all pivot/pseudo variants x "
           "encoders; `pick` = accuracy of the variant the objective ranks first (best / median in brackets).\n",
           "| dataset | text set | n | best / median acc | " + " | ".join(f"{c[2:]} rho (pick)" for c in ucols) + " |",
           "|---|---|---|---|" + "---|" * len(ucols)]
    rhos = {c: [] for c in ucols}
    for (ds, ts), t in df.groupby(["dataset", "text_set"]):
        if len(t) < 5:
            continue
        cells = []
        for c in ucols:
            v = sign.get(c, 1) * t[c]
            ok = v.notna()
            if ok.sum() < 5 or v[ok].nunique() < 2:
                cells.append("")
                continue
            rho = spearmanr(v[ok], t.acc[ok]).statistic
            rhos[c].append(rho)
            cells.append(f"{rho:+.2f} ({t.acc[ok][v[ok].idxmax()]:.3f})")
        out.append(f"| {ds} | {ts} | {len(t)} | {t.acc.max():.3f} / {t.acc.median():.3f} | " + " | ".join(cells) + " |")
    out.append("| mean rho | | | | " + " | ".join(f"{np.mean(rhos[c]):+.2f}" if rhos[c] else "" for c in ucols) + " |")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(REPO / "results"))
    p.add_argument("--out", default=str(REPO / "results" / "summary" / "pivot.md"))
    a = p.parse_args(argv)
    df = load(Path(a.results))
    lines = ["# Bridge methods: CLAP zero-shot vs pivot vs pseudo_procrustes",
             "", "ESC-50: larger_clap_general was likely trained on data that includes ESC-50 (LAION-Audio-630K);",
             "its ESC-50 zero-shot is contaminated and is not evidence for the method.", "## Tables"]
    lines += compact_table(df) + selection_table(df) + bridge_selection_table(df) + ["\n## All variants"] + bridge_tables(df)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
