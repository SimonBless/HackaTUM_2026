"""Reproduce Schnaus et al. 2026 (GeoWarP, "Shared Geometry as a Rosetta Stone") with audio instead of images.

    PY=~/miniconda3/envs/hk-align/bin/python
    CFG=pipeline/alignment/configs/rosetta_esc50.yaml
    $PY -I pipeline/alignment/scripts/rosetta_audio.py export   $CFG        # our stores -> the paper's .pt format
    $PY -I pipeline/alignment/scripts/rosetta_audio.py geometry $CFG        # CKA, mutual k-NN, TSI, QSI
    $PY -I pipeline/alignment/scripts/rosetta_audio.py run      $CFG --jobs 8 [--which unpaired,few_pair,supervised]
    $PY -I pipeline/alignment/scripts/rosetta_audio.py report   $CFG        # tables + few-pair figure

Text embeddings must exist first (hk-text env, pipeline/preprocessing/scripts/embed_text_layers.py with
--models qwen3_8b_paper_gen,qwen3_8b_paper_mean). Fitting, splits, pairs and metrics are the paper's own code
(unpaired-rosetta/experiments/alignment.py); see src/hackatum/rosetta_audio.py.

Outputs (small, in the repo): pipeline/alignment/runs/rosetta_<name>/{results*.jsonl, geometry.json} and
pipeline/alignment/reports/rosetta_<name>.md (+ figures); set ROSETTA_OUT=<folder> to write <folder>/runs and
<folder>/reports instead. `run` resumes: runs finished in any results*.jsonl are skipped.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# this checkout's src/ first: with a shared env whose `hackatum` is installed editable from another checkout, the code of
# the checkout this script lives in must win
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3] / "src"))


import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from hackatum import rosetta_audio as ra
from hackatum.paths import REPO_ROOT

# ROSETTA_OUT redirects results and reports (e.g. to a shared folder when another account runs the grid from a
# read-only checkout); runs/ and reports/ are created below it. Default: the repo's pipeline/alignment.
_OUT = Path(os.environ["ROSETTA_OUT"]) if os.environ.get("ROSETTA_OUT") else REPO_ROOT / "pipeline" / "alignment"
RUNS = _OUT / "runs"
REPORTS = _OUT / "reports"
METRICS = ["foscttm", "mean_rank", "top1", "top5", "label_transfer_accuracy"]


def out_dir(cfg) -> Path:
    d = RUNS / f"rosetta_{cfg['name']}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _worker(cfg, run, threads, workers=1):
    t = time.time()
    rec = ra.run_one(cfg, run, num_workers=workers, num_threads=threads)
    rec["wall_seconds"] = round(time.time() - t, 1)
    return rec


KEY = ("dataset", "model_x", "model_y", "method", "num_pairs", "seed")


def result_files(cfg) -> list[Path]:
    """results.jsonl (local runs) plus results_slurm<job id>.jsonl (one per Slurm job), so that runs on several
    machines never append to the same file; finished runs in any of them are skipped, the report deduplicates."""
    return sorted(out_dir(cfg).glob("results*.jsonl"))


def cmd_run(cfg, args):
    job = os.environ.get("SLURM_JOB_ID")
    results = out_dir(cfg) / (f"results_slurm{job}.jsonl" if job else "results.jsonl")
    done = {"|".join(str(r[k]) for k in KEY) for f in result_files(cfg)
            for r in map(json.loads, f.read_text().splitlines()) if r}
    todo = [r for r in ra.runs(cfg, tuple(args.which.split(","))) if ra.run_key(r) not in done]
    print(f"{len(todo)} runs to do ({len(done)} done) -> {results}", flush=True)
    if args.dry_run:
        for r in todo[:20]:
            print(ra.run_key(r))
        return
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx) as pool, results.open("a") as f:
        futs = {pool.submit(_worker, cfg, asdict(r), args.threads, args.workers): r for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            r = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:  # report and continue with the other runs
                print(f"FAIL {ra.run_key(r)}: {type(e).__name__}: {e}", flush=True)
                continue
            zs = [k for k in rec if k.endswith("_top1")]
            print(f"[{i}/{len(todo)}] {ra.run_key(r)}  FOSCTTM {rec['foscttm']:.3f}  "
                  + "  ".join(f"{k} {rec[k]:.3f}" for k in zs) + f"  {rec['wall_seconds']}s", flush=True)
            f.write(json.dumps(rec) + "\n")
            f.flush()


def load_results(cfg):
    import pandas as pd
    recs = [json.loads(l) for f in result_files(cfg) for l in f.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(recs)
    if len(df):
        df = df.drop_duplicates(subset=list(KEY), keep="first")  # a run finished on two machines counts once
    if len(df):  # <storage dataset>_top1 -> <zero-shot label>_top1 (e.g. "zs_top1", "esc50_top1")
        ren = {}
        for z in ra.zero_shot_specs(cfg):
            for k in ("top1", "top5"):
                ren[f"{z['dataset']}_{k}"] = f"{z['label_name']}_{k}"
        df = df.rename(columns=ren)
    return df


def zs_labels(cfg) -> list[str]:
    return [z["label_name"] for z in ra.zero_shot_specs(cfg)]


def fmt(g, m, pct=False):
    if m not in g or g[m].isna().all():
        return "–"
    s = 100 if pct else 1
    return f"{s * g[m].mean():.{1 if pct else 3}f} ± {s * g[m].std(ddof=1) if len(g) > 1 else 0:.{1 if pct else 3}f}"


def cmd_report(cfg, args):
    df = load_results(cfg)
    ref = ra.reference_levels(cfg)
    geo_f = out_dir(cfg) / "geometry.json"
    geo = json.loads(geo_f.read_text()) if geo_f.exists() else []
    exp = json.loads((Path(cfg["storage"]) / f"{cfg['name']}_export.json").read_text())
    n_train = exp["n_train"]
    L = [f"# GeoWarP on audio: {cfg['name']}", "",
         f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by "
         "`pipeline/alignment/scripts/rosetta_audio.py report` from `results.jsonl` (mean ± std over seeds).", "",
         f"Training corpus {n_train} items (two disjoint halves of {n_train // 2}), validation {exp['n_val']} paired "
         "items. Zero-shot sets: " + ", ".join(f"`{k}` ({v['n']} clips, {len(v['classes'])} classes, chance top-1 "
                                              f"{100 / len(v['classes']):.1f}%, top-5 "
                                              f"{100 * min(5, len(v['classes'])) / len(v['classes']):.1f}%)"
                                              for k, v in exp.get("zero_shot", {}).items()) + ". Audio X: "
         + ", ".join(f"`{k}`" for k in exp["audio"]) + ".", "",
         "Reference levels: FOSCTTM chance 0.5"
         + (f", class-oracle {ref['foscttm_class_oracle']:.3f} (right class, random within class); label transfer "
            f"chance {100 * ref['label_transfer_chance']:.1f}%." if "foscttm_class_oracle" in ref else "."), ""]
    if geo:
        L += ["## Geometry (paired validation set, centred)", "",
              "Paper scores on the clip pairs; the last two columns are our extra diagnostic on the class means "
              "(uses labels).", "",
              "| X | Y | n | CKA | mutual k-NN | TSI | QSI | class-mean CKA | class-mean mutual k-NN |",
              "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {g['model_x']} | {g['model_y']} | {g['n']} | {g['cka']:.3f} | {g['mutual_knn']:.3f} | "
              f"{g['tsi']:.3f} | {g['qsi']:.3f} | {g.get('class_means_cka', float('nan')):.3f} | "
              f"{g.get('class_means_mutual_knn', float('nan')):.3f} (k={g.get('class_means_k')}) |" for g in geo] + [""]
    if len(df):
        zl = zs_labels(cfg)
        cols = [f"{z} top-1 %" for z in zl] + [f"{z} top-5 %" for z in zl]
        head = "| method | X | Y | pairs | seeds | FOSCTTM ↓ | mean rank ↓ | " + "".join(f"{c} | " for c in cols) + \
            "label transfer % |"
        sep = "|" + "---|" * (8 + len(cols))

        def table(sub):
            rows = []
            for (meth, x, y, p), g in sub.groupby(["method", "model_x", "model_y", "num_pairs"], sort=False):
                zs = "".join(f"{v} | " for v in [fmt(g, f"{z}_top1", True) for z in zl] +
                             [fmt(g, f"{z}_top5", True) for z in zl])
                rows.append(f"| {meth} | {x} | {y} | {p} | {len(g)} | {fmt(g, 'foscttm')} | "
                            f"{fmt(g, 'mean_rank')} | {zs}{fmt(g, 'label_transfer_accuracy', True)} |")
            return rows
        un = df[df.num_pairs == 0]
        fp = df[(df.num_pairs > 0) & (df.num_pairs < n_train)].sort_values(["method", "num_pairs"])
        sup = df[df.num_pairs == n_train]
        for title, sub in (("Unpaired (Sec. 4.1)", un), ("Few pairs (Sec. 4.4)", fp),
                           ("Supervised reference (all training pairs)", sup)):
            if len(sub):
                L += [f"## {title}", "", head, sep] + table(sub) + [""]
        if geo and len(un):
            L += geometry_vs_alignment(cfg, geo, un)
        if len(fp):
            fig = plot_few_pair(cfg, df, un, n_train)
            if fig:
                L += [f"![few-pair curve]({fig.name})", ""]
    out = REPORTS / f"rosetta_{cfg['name']}.md"
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    print(f"report -> {out}")


def geometry_vs_alignment(cfg, geo, un) -> list[str]:
    """Sec. 4.3 / Fig. 3c: do the geometry scores predict the unpaired FOSCTTM of GeoWarP across encoder pairs?"""
    import numpy as np
    import pandas as pd
    g = pd.DataFrame(geo)
    f = un[un.method == "ours"].groupby(["model_x", "model_y"])["foscttm"].mean().reset_index()
    m = g.merge(f, on=["model_x", "model_y"])
    if len(m) < 3:
        return ["## Geometry vs alignment (Sec. 4.3)", "",
                f"Needs at least 3 encoder pairs with results; have {len(m)}.", ""]
    from scipy.stats import spearmanr
    out = ["## Geometry vs alignment (Sec. 4.3)", "", "Spearman ρ between each score and the mean FOSCTTM of GeoWarP "
           f"over {len(m)} encoder pairs (negative = more shared geometry, better alignment; paper: CKA ρs = −0.90).",
           "", "| score | ρs | R² (linear) |", "|---|---|---|"]
    for k in ("cka", "mutual_knn", "tsi", "qsi"):
        rho = spearmanr(m[k], m["foscttm"]).statistic
        r2 = np.corrcoef(m[k], m["foscttm"])[0, 1] ** 2
        out.append(f"| {k} | {rho:.2f} | {r2:.2f} |")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, 3.2))
        ax.scatter(m["cka"], m["foscttm"])
        for r in m.itertuples():
            ax.annotate(f"{r.model_x}/{r.model_y.split('__')[0]}", (r.cka, r.foscttm), fontsize=6)
        ax.set_xlabel("CKA (paired validation)")
        ax.set_ylabel("FOSCTTM ↓ (GeoWarP, unpaired)")
        fig.tight_layout()
        path = REPORTS / f"rosetta_{cfg['name']}_geometry.png"
        fig.savefig(path, dpi=130)
        out += ["", f"![geometry vs alignment]({path.name})"]
    except ImportError:
        pass
    return out + [""]


def plot_few_pair(cfg, df, un, n_train):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    models = cfg["experiments"]["few_pair"].get("models", cfg["text"]["models"][:1])
    ys = {ra.y_name(m, cfg) for m in models}
    sub = df[df.model_y.isin(ys) & (df.num_pairs < n_train)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    if not zs_labels(cfg):
        return None
    z0 = zs_labels(cfg)[0]
    for ax, (m, title) in zip(axes, (("foscttm", "FOSCTTM ↓"), (f"{z0}_top1", f"{z0} zero-shot top-1 ↑"),
                                     (f"{z0}_top5", f"{z0} zero-shot top-5 ↑"))):
        for meth, g in sub.groupby("method"):
            if meth == "mini-vec2vec":
                continue
            s = g.groupby("num_pairs")[m].agg(["mean", "std"]).reset_index().sort_values("num_pairs")
            if meth != "ours" and 0 in s.num_pairs.values:
                s = s[s.num_pairs > 0]
            x = s.num_pairs.replace(0, 0.5)
            ax.errorbar(x, s["mean"], yerr=s["std"].fillna(0), marker="o", ms=3, capsize=2, label=meth,
                        lw=2.2 if meth == "ours" else 1.2)
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("known pairs (0 plotted at 0.5)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    path = REPORTS / f"rosetta_{cfg['name']}_few_pair.png"
    fig.savefig(path, dpi=130)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["export", "geometry", "run", "report"])
    ap.add_argument("config")
    ap.add_argument("--force", action="store_true", help="export: overwrite existing .pt files")
    ap.add_argument("--which", default="unpaired,few_pair,supervised")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1, help="threads for the readout assignments of one run "
                    "(results do not depend on it)")
    ap.add_argument("--workers", type=int, default=1, help="processes for the 30 initialisation restarts of one GeoWarP "
                    "run (results do not depend on it); jobs x workers should stay <= cores")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = ra.load_config(args.config)
    if args.command == "export":
        print(json.dumps(ra.export(cfg, force=args.force), indent=1, default=str)[:3000])
    elif args.command == "geometry":
        g = ra.geometry(cfg)
        (out_dir(cfg) / "geometry.json").write_text(json.dumps(g, indent=1))
        for r in g:
            print(r)
    elif args.command == "run":
        cmd_run(cfg, args)
    else:
        cmd_report(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
