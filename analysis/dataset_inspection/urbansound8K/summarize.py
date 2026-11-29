"""UrbanSound8K summary. Run after scan.py + hash_audio.py:  python -I summarize.py"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from summarize_lib import *  # noqa

c = load(HERE)
c["split"] = "fold" + c.fold.astype(str).str.zfill(2)
c["slice_len"] = c["end"] - c["start"]

# Cross-check against the CSV shipped alongside (read-only).
ref = pd.read_csv(os.path.expanduser("~/datasets/urbansound8K/UrbanSound8K.csv"))
m = c.merge(ref, on="slice_file_name", suffixes=("", "_csv"))
csv_check = dict(csv_rows=len(ref), matched=len(m),
                 label_mismatch=int((m["class"] != m["class_csv"]).sum()),
                 fold_mismatch=int((m["fold"] != m["fold_csv"]).sum()))

cs = class_stats(c, "class")
cid = c.groupby("class").classID.first()
ANIMAL = {"dog_bark"}
extra = {k: {"classID": int(cid[k]), "animal": "yes" if k in ANIMAL else "",
             "fg(sal=1)": int(((c["class"] == k) & (c.salience == 1)).sum()),
             "bg(sal=2)": int(((c["class"] == k) & (c.salience == 2)).sum()),
             "n_fsID": int(c[c["class"] == k].fsID.nunique()),
             "median_dur": round(float(c[c["class"] == k].duration_s.median()), 2)} for k in cs["counts"]}

s = dict(
    dataset="urbansound8K",
    source=dict(hf_repo="danavery/urbansound8K", revision="8aa9177a0c5a6949ee4ee4b7fcabb01dfd4ae466",
                licence="CC BY-NC 4.0 (HF card)", local="~/datasets/urbansound8K"),
    schema={k: str(v) for k, v in c.dtypes.items()},
    rows_total=len(c), rows_per_split=c.split.value_counts().sort_index().to_dict(),
    duration_all=dur_stats(c.duration_s), per_split=per_split(c), audio_format=audio_format(c),
    duration_vs_metadata=dict(abs_diff_decoded_minus_end_start=dur_stats((c.duration_s - c.slice_len).abs())),
    labels=cs, class_extra=extra, csv_crosscheck=csv_check,
    salience=c.salience.value_counts().to_dict(),
    freesound_sources=dict(n_unique_fsID=int(c.fsID.nunique()),
                           fsID_spanning_folds=int((c.groupby("fsID").fold.nunique() > 1).sum()),
                           fsID_with_multiple_classes=int((c.groupby("fsID")["class"].nunique() > 1).sum()),
                           slices_per_fsID_median=float(c.groupby("fsID").size().median()),
                           slices_per_fsID_max=int(c.groupby("fsID").size().max())),
    animal_classes=sorted(ANIMAL),
    duplicates=duplicates(c, "class"),
    text_fields=["class (10 snake_case names)", "no descriptions; fsID links to Freesound page (tags/descriptions available online only)"],
)
s["duration_vs_metadata"]["abs_diff_decoded_minus_end_start"].pop("total_hours")
save_json(s, os.path.join(HERE, "summary.json"))

L = common_md("UrbanSound8K", s)
L += ["## Labels", "", balance_md(cs),
      "- Clip-level (<=4 s slices of annotated occurrences), single-label; salience 1=foreground, 2=background.",
      f"- Salience counts: {s['salience']}",
      f"- Freesound sources: {s['freesound_sources']}",
      f"- CSV cross-check vs UrbanSound8K.csv: {csv_check}",
      "- Animal classes: dog_bark only (children_playing = human).",
      "", class_table_md(cs, extra), ""]
open(os.path.join(HERE, "summary.md"), "w").write("\n".join(L))
print("\n".join(L))
