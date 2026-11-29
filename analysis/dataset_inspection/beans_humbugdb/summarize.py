"""BEANS HumBugDB summary. Run after scan.py + hash_audio.py:  python -I summarize.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from summarize_lib import *  # noqa

# Expansion of the abbreviated labels (my annotation, NOT in the dataset).
EXPAND = {
    "an arabiensis": ("Anopheles arabiensis", "Anopheles", "species"),
    "an gambiae ss": ("Anopheles gambiae sensu stricto", "Anopheles", "species (s.s.)"),
    "an funestus ss": ("Anopheles funestus sensu stricto", "Anopheles", "species (s.s.)"),
    "an funestus sl": ("Anopheles funestus sensu lato (species group)", "Anopheles", "species complex (s.l.)"),
    "an squamosus": ("Anopheles squamosus", "Anopheles", "species"),
    "an dirus": ("Anopheles dirus", "Anopheles", "species (complex)"),
    "an harrisoni": ("Anopheles harrisoni", "Anopheles", "species"),
    "an maculatus": ("Anopheles maculatus", "Anopheles", "species (complex)"),
    "ae aegypti": ("Aedes aegypti", "Aedes", "species"),
    "culex quinquefasciatus": ("Culex quinquefasciatus", "Culex", "species"),
    "culex pipiens complex": ("Culex pipiens complex", "Culex", "species complex"),
    "ma uniformis": ("Mansonia uniformis", "Mansonia", "species"),
    "others": ("other / unidentified mosquito species", "-", "catch-all"),
    "non-mosquito": ("background / non-mosquito audio", "-", "negative"),
}

c = load(HERE)
cs = class_stats(c, "label")
srmix = c.groupby(["label", "sr"]).size().unstack(fill_value=0)
extra = {k: {"expanded(annot.)": EXPAND.get(k, ("?",))[0], "genus": EXPAND.get(k, ("", "?"))[1],
             "rank(annot.)": EXPAND.get(k, ("", "", "?"))[2],
             "median_dur_s": round(float(c[c.label == k].duration_s.median()), 2),
             "hours": round(float(c[c.label == k].duration_s.sum() / 3600), 2),
             "n@8kHz": int(srmix.loc[k].get(8000, 0)), "n@44.1kHz": int(srmix.loc[k].get(44100, 0))}
         for k in cs["counts"]}
nodup = c[c.split != "train_low"]

s = dict(
    dataset="beans_humbugdb",
    source=dict(hf_repo="DBD-research-group/beans_humbugdb", revision="3b1dc1e30c6f6e382749f1ca2ae5f993ec67a537",
                licence="not stated on HF card; HumBugDB (Kiskin et al. 2021) is released under CC BY 4.0 on Zenodo",
                local="~/datasets/beans_humbugdb"),
    schema={k: str(v) for k, v in c.dtypes.items()},
    rows_total=len(c), rows_per_split=c.split.value_counts().sort_index().to_dict(),
    duration_all=dur_stats(c.duration_s), per_split=per_split(c),
    duration_excluding_train_low=dur_stats(nodup.duration_s),
    audio_format=audio_format(c),
    labels=cs, class_extra=extra,
    n_mosquito_species_like_classes=sum(1 for k in cs["counts"] if k not in ("others", "non-mosquito")),
    genera={g: [k for k in cs["counts"] if EXPAND.get(k, ("", ""))[1] == g] for g in ["Anopheles", "Aedes", "Culex", "Mansonia"]},
    sample_rate_shortcut=dict(
        majority_label_accuracy_from_sr=float(c.groupby("sr").label.agg(lambda x: x.value_counts().iloc[0]).sum() / len(c)),
        chance_majority_class=float(c.label.value_counts().iloc[0] / len(c))),
    duplicates=duplicates(c, "label"),
    split_overlap=[split_overlap(c, a, b) for a, b in
                   [("train_low", "train"), ("train", "valid"), ("train", "test"), ("valid", "test")]],
    text_fields=["label: abbreviated lowercase binomials ('an' = Anopheles, 'ae' = Aedes, 'ma' = Mansonia), "
                 "'ss'/'sl' = sensu stricto/lato, plus 'others' and 'non-mosquito'", "path: numeric wav name"],
)
save_json(s, os.path.join(HERE, "summary.json"))

L = common_md("BEANS HumBugDB (mosquito wingbeat)", s)
L += [f"- Duration excluding train_low (which is a strict subset of train; n={len(nodup)}): {fmt_dur(s['duration_excluding_train_low'])}",
      f"- Split overlaps (unique audio shared): {s['split_overlap']}",
      f"- Sample-rate shortcut (majority label per sr): {s['sample_rate_shortcut']}", "",
      "## Labels", "", balance_md(cs),
      f"- {s['n_mosquito_species_like_classes']} mosquito species/complex classes + 'others' + 'non-mosquito'. Species-level, clip-level, single-label.",
      "- Mixed granularity: 'an funestus ss' (species) vs 'an funestus sl' (species group) and 'culex pipiens complex'.",
      "- Sound source is wingbeat flight tone (not vocalisation); no call types.",
      "", class_table_md(cs, extra), ""]
open(os.path.join(HERE, "summary.md"), "w").write("\n".join(L))
print("\n".join(L))
