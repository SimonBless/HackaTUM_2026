"""ESC-50 summary. Run after scan.py + hash_audio.py:
  python -I summarize.py  (writes summary.json / summary.md next to this file)"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from summarize_lib import *  # noqa

# Official ESC-50 major categories: target // 10 (Piczak 2015 / repo README).
MAJOR = {0: "Animals", 1: "Natural soundscapes & water sounds", 2: "Human, non-speech sounds",
         3: "Interior/domestic sounds", 4: "Exterior/urban noises"}
# Judgement: biological animal sound sources. 'insects' = flying-insect buzz (wingbeat,
# not a vocalisation); crickets = stridulation; chirping_birds = bird song.
ANIMAL_VOCAL = {"dog", "rooster", "pig", "cow", "frog", "cat", "hen", "sheep", "crow", "chirping_birds"}
ANIMAL_NONVOCAL = {"insects", "crickets"}

c = load(HERE)
c["split"] = "fold" + c.fold.astype(str)
c["major_category"] = (c.target // 10).map(MAJOR)
assert c.groupby("category").target.nunique().max() == 1

cs = class_stats(c, "category")
tgt = c.groupby("category").target.first()
extra = {k: {"target": int(tgt[k]), "major": MAJOR[int(tgt[k]) // 10],
             "animal": ("vocal" if k in ANIMAL_VOCAL else "non-vocal" if k in ANIMAL_NONVOCAL else ""),
             "esc10": bool(c[c.category == k].esc10.iloc[0])} for k in cs["counts"]}
cs["counts"] = dict(sorted(cs["counts"].items(), key=lambda kv: tgt[kv[0]]))
cs["counts_by_split"] = {k: cs["counts_by_split"][k] for k in cs["counts"]}

s = dict(
    dataset="esc50",
    source=dict(hf_repo="ashraq/esc50", revision="unknown (no .cache metadata; shard filenames+sizes match current main e3e2a63f)",
                licence="CC BY-NC 3.0 (per local README / original ESC-50 repo)", local="~/datasets/esc50"),
    schema={k: str(v) for k, v in c.dtypes.items()},
    rows_total=len(c), rows_per_split=c.split.value_counts().sort_index().to_dict(),
    duration_all=dur_stats(c.duration_s), per_split=per_split(c), audio_format=audio_format(c),
    labels=cs, class_extra=extra,
    major_categories={m: sorted(c[c.major_category == m].category.unique().tolist()) for m in MAJOR.values()},
    animal_classes=dict(vocal=sorted(ANIMAL_VOCAL), non_vocal=sorted(ANIMAL_NONVOCAL),
                        n_clips=int(c.category.isin(ANIMAL_VOCAL | ANIMAL_NONVOCAL).sum())),
    esc10=dict(n_classes=int(c[c.esc10].category.nunique()), classes=sorted(c[c.esc10].category.unique())),
    source_recordings=dict(n_unique_src_file=int(c.src_file.nunique()),
                           clips_per_src_file=dur_stats(c.groupby("src_file").size().rename("x")) ,
                           src_files_spanning_folds=int((c.groupby("src_file").fold.nunique() > 1).sum()),
                           takes=c["take"].value_counts().to_dict()),
    duplicates=duplicates(c, "category"),
    text_fields=["category (50 short English names, snake_case)", "major_category (derived, 5 groups)",
                 "filename/src_file/take = Freesound provenance (no free-text)"],
)
s["source_recordings"]["clips_per_src_file"].pop("total_hours")
_sil = os.path.join(HERE, "silence.csv")  # from silence.py (full decode of all clips)
if os.path.exists(_sil):
    sil = pd.read_csv(_sil)
    s["silence_padding"] = dict(active_span=dur_stats(sil.active_span_s), n_active_lt_4p5s=int((sil.active_span_s < 4.5).sum()),
                                n_zero_frac_gt_20pct=int((sil.zero_frac > .2).sum()),
                                shortest_median_active_by_class=sil.groupby("category").active_span_s.median().sort_values().head(8).round(2).to_dict())
save_json(s, os.path.join(HERE, "summary.json"))

L = common_md("ESC-50", s)
L += ["## Labels", "", balance_md(cs), "- Clip-level, single-label, 5 folds x 8 clips/class (perfectly balanced).",
      f"- Hierarchy: 5 official major categories (target//10), 10 classes each. ESC-10 subset: {s['esc10']['n_classes']} classes.",
      f"- Animal classes: vocal {sorted(ANIMAL_VOCAL)}; non-vocal animal {sorted(ANIMAL_NONVOCAL)} ({s['animal_classes']['n_clips']} clips).",
      f"- Freesound source recordings: {s['source_recordings']['n_unique_src_file']} unique src_file; "
      f"{s['source_recordings']['src_files_spanning_folds']} src_files span >1 fold.",
      (f"- Silence padding (measured, all clips): {s['silence_padding']['n_active_lt_4p5s']} clips have <4.5 s between first/last non-silent sample; "
       f"{s['silence_padding']['n_zero_frac_gt_20pct']} clips are >20% exact zeros; shortest classes: {s['silence_padding']['shortest_median_active_by_class']}") if "silence_padding" in s else "",
      "", class_table_md(cs, extra), ""]
open(os.path.join(HERE, "summary.md"), "w").write("\n".join(L))
print("\n".join(L))
