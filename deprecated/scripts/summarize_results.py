"""Collect results/*.json into one tidy table (CSV + markdown), averaged over seeds.

    python -I deprecated/scripts/summarize_results.py [--results results] [--out results/summary] [--dataset zebra_finch]

One row per dataset / audio encoder / variant / layer / text encoder / text set / method / params / tag / split /
label level. Columns: number of seeds, every accuracy as mean and std over seeds (population std, 0 for one
seed), chance, the mean accuracy of both nulls, p-values (median and max over seeds), single-run gates
(``gate_runs`` = passed/total) and ``gate`` (PLAN decision 7: every run passes and there are >= 3 seeds).
Anchor runs are grouped by the number of anchor classes (the classes themselves depend on the seed).
``oracle`` rows used labels to fit (pairs, centroids or anchor classes) and are never unpaired results.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))  # this checkout's code, also under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KEYS = ["dataset", "audio_encoder", "audio_variant", "layer", "text_encoder", "text_set", "method", "params",
        "tag", "split", "level", "oracle"]
ACCS = ["acc", "acc_top3", "acc_mean", "acc_csls", "acc_balanced", "cluster_acc", "acc_non_anchor",
        "pseudo_label_acc", "self_train_start_acc"]
TAG = re.compile(r"_s\d+_(?:fit|heldout)(?:_(?P<tag>.+))?$")
# run-level settings that are not method hyperparameters but change the experiment
SETTINGS = ("text_reduce", "n_anchor_classes", "anchors_per_class")


def _fmt_params(r: dict) -> str:
    params = dict(r.get("params") or {})
    for k in SETTINGS:
        v = r.get(k)
        if v not in (None, 0, "none") and k not in params:
            params[k] = v
    return ",".join(f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in sorted(params.items()))


def _tag(r: dict) -> str:
    if r.get("tag") is not None:
        return str(r["tag"])
    m = TAG.search(str(r.get("run_id", "")))
    return (m["tag"] or "") if m else ""


def rows(results: list[dict]) -> pd.DataFrame:
    out = []
    for r in results:
        if not isinstance(r, dict) or "metrics" not in r:
            continue
        for level, m in r["metrics"].items():
            row = {k: r.get(k) for k in KEYS if k not in ("params", "tag", "level")}
            row.update(params=_fmt_params(r), tag=_tag(r), level=level, seed=r.get("seed"),
                       oracle=bool(r.get("oracle")), seconds=r.get("seconds"), run_id=r.get("run_id"),
                       chance=m.get("chance"), n_classes=m.get("n_classes"), n_clips=m.get("n_clips"),
                       p_rot=m.get("p_value"), p_shuf=m.get("p_shuffled_acc"), gate_run=bool(m.get("gate")))
            fit_info = r.get("fit_info") or {}
            st = (fit_info.get("self_train_acc") or {}).get(level)
            for k in ACCS:
                v = m.get(k, fit_info.get(k))
                row[k] = np.nan if v is None else v
            if st:
                row["self_train_start_acc"] = st[0]  # accuracy of the map before self-training
            base = r.get("baselines") or {}
            row["null_rot_acc"] = base.get("random_rotation", {}).get(level, {}).get("acc", {}).get("mean", np.nan)
            row["null_shuf_acc"] = base.get("shuffled_text", {}).get(level, {}).get("acc", {}).get("mean", np.nan)
            out.append(row)
    return pd.DataFrame(out)


def summarize(runs: pd.DataFrame, min_seeds: int = 3) -> pd.DataFrame:
    if runs.empty:
        return pd.DataFrame(columns=KEYS)
    out = []
    for key, g in runs.groupby(KEYS, dropna=False, sort=True):
        g = g.drop_duplicates("seed", keep="last")  # a re-run of the same seed replaces the older file
        row = dict(zip(KEYS, key))
        row["n_seeds"] = len(g)
        row["seeds"] = " ".join(str(s) for s in sorted(g["seed"]))
        row["chance"] = g["chance"].mean()
        for k in ACCS:
            row[k] = g[k].mean()
            row[f"{k}_std"] = g[k].std(ddof=0)
        row["acc_min"], row["acc_max"] = g["acc"].min(), g["acc"].max()
        row["null_rot_acc"], row["null_shuf_acc"] = g["null_rot_acc"].mean(), g["null_shuf_acc"].mean()
        row["p_rot_median"], row["p_rot_max"] = g["p_rot"].median(), g["p_rot"].max()
        row["p_shuf_median"], row["p_shuf_max"] = g["p_shuf"].median(), g["p_shuf"].max()
        row["gate_runs"] = f"{int(g['gate_run'].sum())}/{len(g)}"
        row["gate"] = bool(g["gate_run"].all() and len(g) >= min_seeds)
        row["n_classes"], row["n_clips"] = g["n_classes"].iloc[0], g["n_clips"].iloc[0]
        row["seconds"] = g["seconds"].mean()
        out.append(row)
    df = pd.DataFrame(out)
    return df.sort_values(["dataset", "level", "split", "acc"], ascending=[True, True, True, False],
                          kind="stable").reset_index(drop=True)


def _pct(mean, std=None) -> str:
    if mean is None or pd.isna(mean):
        return "–"
    return f"{100 * mean:.1f}" + (f" ± {100 * std:.1f}" if std is not None and not pd.isna(std) else "")


def to_markdown(df: pd.DataFrame) -> str:
    head = ["dataset", "level", "audio", "layer", "text enc", "text set", "method", "params", "tag", "split",
            "oracle", "seeds", "chance", "acc", "top-3", "acc mean", "CSLS", "balanced", "non-anchor", "pseudo-lab", "cluster", "null rot",
            "p rot (max)", "p shuf (max)", "gate"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in df.itertuples(index=False):
        audio = r.audio_encoder if r.audio_variant in (None, "resample") else f"{r.audio_encoder}/{r.audio_variant}"
        cells = [r.dataset, r.level, audio, r.layer, r.text_encoder, r.text_set, r.method, r.params or "–",
                 r.tag or "–", r.split, "yes" if r.oracle else "", r.n_seeds, _pct(r.chance),
                 _pct(r.acc, r.acc_std), _pct(r.acc_top3), _pct(r.acc_mean), _pct(r.acc_csls),
                 _pct(r.acc_balanced), _pct(r.acc_non_anchor), _pct(r.pseudo_label_acc), _pct(r.cluster_acc),
                 _pct(r.null_rot_acc),
                 "–" if pd.isna(r.p_rot_max) else f"{r.p_rot_max:.3f}",
                 "–" if pd.isna(r.p_shuf_max) else f"{r.p_shuf_max:.3f}",
                 ("PASS" if r.gate else f"{r.gate_runs}")]
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |")
    note = ("Accuracies in % (mean ± std over seeds). `gate` = PASS if every seed passes the single-run gate and "
            "there are at least 3 seeds, otherwise passed/total runs. `oracle` rows used labels for fitting. "
            "`non-anchor` = accuracy on the classes that were not given as anchors; `pseudo-lab` = accuracy of "
            "the cluster-to-class matching of cluster_qap on the fit clips.")
    return "\n".join(lines) + "\n\n" + note + "\n"


def load(results_dir: Path) -> list[dict]:
    out = []
    for p in sorted(Path(results_dir).glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError) as e:  # a file being written by a running job
            print(f"skipping {p.name}: {e}", file=sys.stderr)
    return out


def main(argv=None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=None, help="directory with the run JSONs (default: RESULTS)")
    p.add_argument("--out", type=Path, default=None, help="output prefix (default: <results>/summary)")
    p.add_argument("--dataset", nargs="*", default=None)
    p.add_argument("--method", nargs="*", default=None)
    p.add_argument("--tag", nargs="*", default=None)
    p.add_argument("--min-seeds", type=int, default=3)
    a = p.parse_args(argv)
    if a.results is None:
        from hackatum.paths import RESULTS

        a.results = RESULTS
    runs = rows(load(a.results))
    for col, keep in (("dataset", a.dataset), ("method", a.method), ("tag", a.tag)):
        if keep and not runs.empty:
            runs = runs[runs[col].isin(keep)]
    df = summarize(runs, a.min_seeds)
    out = a.out or a.results / "summary"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".md").write_text(to_markdown(df))
    print(f"{len(runs)} run-levels -> {len(df)} rows: {out.with_suffix('.csv')} , {out.with_suffix('.md')}")
    return df


if __name__ == "__main__":
    main()
