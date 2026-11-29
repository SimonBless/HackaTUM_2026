"""Shared helpers for per-dataset summaries (operates on clips.csv + hashes.csv
written by scan.py / hash_audio.py; never touches ~/datasets)."""
import json
import os

import numpy as np
import pandas as pd


def load(ds_dir):
    c = pd.read_csv(os.path.join(ds_dir, "clips.csv"))
    h = pd.read_csv(os.path.join(ds_dir, "hashes.csv"))
    assert (c.shard.values == h.shard.values).all() and len(c) == len(h)
    c["md5"] = h.md5.values
    return c


def dur_stats(s):
    s = s.dropna().astype(float)
    q = np.percentile(s, [0, 5, 25, 50, 75, 95, 100])
    return dict(n=int(len(s)), min=q[0], p5=q[1], p25=q[2], median=q[3], mean=float(s.mean()),
                p75=q[4], p95=q[5], max=q[6], total_hours=float(s.sum() / 3600))


def audio_format(c):
    g = c.groupby(["fmt", "subtype", "sr", "channels"], dropna=False).size().reset_index(name="n")
    return dict(
        sample_rates={int(k): int(v) for k, v in c.sr.value_counts().sort_index().items()},
        channels={int(k): int(v) for k, v in c.channels.value_counts().sort_index().items()},
        container_subtype={f"{a}/{b}": int(n) for (a, b), n in c.groupby(["fmt", "subtype"]).size().items()},
        n_decode_errors=int(c.decode_err.notna().sum()),
        total_encoded_GB=float(c.nbytes.sum() / 1e9),
        combos=g.to_dict("records"),
    )


def class_stats(c, label, splits=True):
    vc = c[label].value_counts()
    out = dict(
        label_column=label, n_classes=int(vc.size),
        per_class_min=int(vc.min()), per_class_median=float(vc.median()), per_class_max=int(vc.max()),
        imbalance_max_over_min=float(vc.max() / vc.min()),
        n_classes_ge20=int((vc >= 20).sum()), n_classes_ge100=int((vc >= 100).sum()),
        n_classes_ge1000=int((vc >= 1000).sum()),
        counts=vc.to_dict(),
    )
    if splits and c.split.nunique() > 1:
        out["counts_by_split"] = c.groupby([label, "split"]).size().unstack(fill_value=0).loc[vc.index].to_dict("index")
        out["n_classes_by_split"] = c.groupby("split")[label].nunique().to_dict()
    return out


def class_duration(c, label):
    g = c.groupby(label).duration_s.agg(["count", "median", "mean", "sum"])
    g["sum_hours"] = g["sum"] / 3600
    return g.drop(columns="sum").sort_values("count", ascending=False).round(3).to_dict("index")


def duplicates(c, label=None):
    g = c.groupby("md5")
    out = dict(n_rows=int(len(c)), n_unique_audio=int(c.md5.nunique()))
    combos = g.split.agg(lambda s: "+".join(sorted(s)))
    out["dup_groups_by_split_combo"] = combos[g.size() > 1].value_counts().to_dict()
    if label:
        nl = g[label].nunique()
        out["n_audio_with_conflicting_labels"] = int((nl > 1).sum())
        if (nl > 1).any():
            bad = c[c.md5.isin(nl[nl > 1].index)]
            out["conflicting_label_pairs"] = (bad.groupby("md5")[label]
                                              .agg(lambda s: " | ".join(sorted(set(s))))
                                              .value_counts().to_dict())
    return out


def split_overlap(c, a, b):
    A, B = set(c[c.split == a].md5), set(c[c.split == b].md5)
    return dict(pair=f"{a}/{b}", n_a=len(A), n_b=len(B), shared_unique_audio=len(A & B))


def per_split(c):
    return {s: dict(rows=int(len(d)), **{"duration": dur_stats(d.duration_s)})
            for s, d in c.groupby("split")}


class NpEnc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, cls=NpEnc, default=str)


def md_table(rows, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "")) for k in cols) + " |")
    return "\n".join(lines)


def fmt_dur(d):
    return (f"min {d['min']:.3f}s / p5 {d['p5']:.2f} / median {d['median']:.2f} / mean {d['mean']:.2f} / "
            f"p95 {d['p95']:.2f} / max {d['max']:.1f}s; total {d['total_hours']:.2f} h (n={d['n']})")


def common_md(name, s):
    L = [f"# {name}", "", f"Source: `{s['source']['hf_repo']}` @ `{s['source']['revision']}`  ",
         f"Licence: {s['source'].get('licence')}", "",
         "All numbers are **measured over all rows** (headers decoded with soundfile) unless marked as estimate/external.", "",
         "## Rows and durations", ""]
    L.append(f"- Rows: {s['rows_total']} ({', '.join(f'{k}: {v}' for k, v in s['rows_per_split'].items())})")
    L.append(f"- Duration (all rows): {fmt_dur(s['duration_all'])}")
    for sp, d in s["per_split"].items():
        L.append(f"  - {sp}: {fmt_dur(d['duration'])}")
    a = s["audio_format"]
    L += [f"- Sample rates (Hz: n): {a['sample_rates']}", f"- Channels: {a['channels']}",
          f"- Codec: {a['container_subtype']}; decode errors: {a['n_decode_errors']}; encoded size {a['total_encoded_GB']:.2f} GB",
          "", "## Duplicates / leakage (md5 of encoded audio bytes)", "", "```", json.dumps(s["duplicates"], indent=1), "```", ""]
    return L


def class_table_md(cs, extra=None, top=None):
    counts = cs["counts"]
    keys = list(counts)
    split_cols = []
    if "counts_by_split" in cs:
        split_cols = list(next(iter(cs["counts_by_split"].values())).keys())
    rows = []
    for k in keys:
        r = {"class": k, "n": counts[k]}
        if split_cols:
            r.update(cs["counts_by_split"][k])
        if extra:
            r.update(extra.get(k, {}))
        rows.append(r)
    cols = ["class", "n"] + split_cols + (list(next(iter(extra.values())).keys()) if extra else [])
    if top and len(rows) > 2 * top:
        return ("Top %d:\n\n" % top + md_table(rows[:top], cols) + "\n\nBottom %d:\n\n" % top
                + md_table(rows[-top:], cols))
    return md_table(rows, cols)


def balance_md(cs):
    return (f"- Classes: **{cs['n_classes']}** (column `{cs['label_column']}`); per-class min/median/max = "
            f"{cs['per_class_min']}/{cs['per_class_median']:g}/{cs['per_class_max']} (max/min {cs['imbalance_max_over_min']:.1f}); "
            f"classes with >=20: {cs['n_classes_ge20']}, >=100: {cs['n_classes_ge100']}, >=1000: {cs['n_classes_ge1000']}")
