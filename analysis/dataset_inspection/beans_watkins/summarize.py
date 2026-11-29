"""BEANS Watkins summary. Run after scan.py + hash_audio.py:  python -I summarize.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from summarize_lib import *  # noqa

# Scientific names (my annotation, NOT in the dataset) for the 31 Watkins common names,
# plus higher group. Used only to judge text-side richness / taxonomy depth.
SCI = {
    "Atlantic_Spotted_Dolphin": ("Stenella frontalis", "Odontoceti/Delphinidae"),
    "Bearded_Seal": ("Erignathus barbatus", "Pinnipedia/Phocidae"),
    "Beluga,_White_Whale": ("Delphinapterus leucas", "Odontoceti/Monodontidae"),
    "Bottlenose_Dolphin": ("Tursiops truncatus", "Odontoceti/Delphinidae"),
    "Bowhead_Whale": ("Balaena mysticetus", "Mysticeti/Balaenidae"),
    "Clymene_Dolphin": ("Stenella clymene", "Odontoceti/Delphinidae"),
    "Common_Dolphin": ("Delphinus delphis", "Odontoceti/Delphinidae"),
    "False_Killer_Whale": ("Pseudorca crassidens", "Odontoceti/Delphinidae"),
    "Fin,_Finback_Whale": ("Balaenoptera physalus", "Mysticeti/Balaenopteridae"),
    "Frasers_Dolphin": ("Lagenodelphis hosei", "Odontoceti/Delphinidae"),
    "Grampus,_Rissos_Dolphin": ("Grampus griseus", "Odontoceti/Delphinidae"),
    "Harp_Seal": ("Pagophilus groenlandicus", "Pinnipedia/Phocidae"),
    "Humpback_Whale": ("Megaptera novaeangliae", "Mysticeti/Balaenopteridae"),
    "Killer_Whale": ("Orcinus orca", "Odontoceti/Delphinidae"),
    "Leopard_Seal": ("Hydrurga leptonyx", "Pinnipedia/Phocidae"),
    "Long-Finned_Pilot_Whale": ("Globicephala melas", "Odontoceti/Delphinidae"),
    "Melon_Headed_Whale": ("Peponocephala electra", "Odontoceti/Delphinidae"),
    "Minke_Whale": ("Balaenoptera acutorostrata", "Mysticeti/Balaenopteridae"),
    "Narwhal": ("Monodon monoceros", "Odontoceti/Monodontidae"),
    "Northern_Right_Whale": ("Eubalaena glacialis", "Mysticeti/Balaenidae"),
    "Pantropical_Spotted_Dolphin": ("Stenella attenuata", "Odontoceti/Delphinidae"),
    "Ross_Seal": ("Ommatophoca rossii", "Pinnipedia/Phocidae"),
    "Rough-Toothed_Dolphin": ("Steno bredanensis", "Odontoceti/Delphinidae"),
    "Short-Finned_Pacific_Pilot_Whale": ("Globicephala macrorhynchus", "Odontoceti/Delphinidae"),
    "Southern_Right_Whale": ("Eubalaena australis", "Mysticeti/Balaenidae"),
    "Sperm_Whale": ("Physeter macrocephalus", "Odontoceti/Physeteridae"),
    "Spinner_Dolphin": ("Stenella longirostris", "Odontoceti/Delphinidae"),
    "Striped_Dolphin": ("Stenella coeruleoalba", "Odontoceti/Delphinidae"),
    "Walrus": ("Odobenus rosmarus", "Pinnipedia/Odobenidae"),
    "Weddell_Seal": ("Leptonychotes weddellii", "Pinnipedia/Phocidae"),
    "White-beaked_Dolphin": ("Lagenorhynchus albirostris", "Odontoceti/Delphinidae"),
    "White-sided_Dolphin": ("Lagenorhynchus acutus", "Odontoceti/Delphinidae"),
}

c = load(HERE)
cs = class_stats(c, "label")
missing = sorted(set(cs["counts"]) - set(SCI))
dd = c.groupby("label").duration_s.median()
srs = c.groupby("label").sr.agg(lambda s: ",".join(str(int(x)) for x in sorted(s.unique())))
extra = {k: {"sci_name(annot.)": SCI.get(k, ("?", "?"))[0], "group(annot.)": SCI.get(k, ("?", "?"))[1],
             "median_dur_s": round(float(dd[k]), 2), "sample_rates": srs[k]} for k in cs["counts"]}

nodup = c.drop_duplicates("md5")
s = dict(
    dataset="beans_watkins",
    source=dict(hf_repo="DBD-research-group/beans_watkins", revision="e57b7eb6e0868ceec03f75b31e6d7bac28dbd98a",
                licence="not stated on HF card; Watkins MMSD 'best of' cuts are free for personal/academic use (WHOI) -- check before redistribution",
                local="~/datasets/beans_watkins"),
    schema={k: str(v) for k, v in c.dtypes.items()},
    rows_total=len(c), rows_per_split=c.split.value_counts().sort_index().to_dict(),
    duration_all=dur_stats(c.duration_s), per_split=per_split(c),
    duration_unique_audio=dur_stats(nodup.duration_s),
    audio_format=audio_format(c),
    labels=cs, class_extra=extra, labels_missing_sci_annotation=missing,
    groups_annotated={g: sum(1 for k in cs["counts"] if SCI.get(k, ("", ""))[1].startswith(g))
                      for g in ["Odontoceti", "Mysticeti", "Pinnipedia"]},
    duplicates=duplicates(c, "label"),
    split_overlap=[split_overlap(c, a, b) for a, b in
                   [("train_low", "train"), ("train", "valid"), ("train", "test"), ("valid", "test")]],
    unnamed0=dict(n_unique=int(c["Unnamed: 0"].nunique()), note="original BEANS row index; train_low rows reuse train indices"),
    sample_rate_shortcut=dict(
        majority_label_accuracy_from_sr=float(c.groupby("sr").label.agg(lambda x: x.value_counts().iloc[0]).sum() / len(c)),
        chance_majority_class=float(c.label.value_counts().iloc[0] / len(c)),
        n_distinct_sr=int(c.sr.nunique()),
        note="accuracy of predicting the species from the WAV sample rate alone (all rows)"),
    text_fields=["label: English common name (underscores, some with synonyms e.g. 'Grampus,_Rissos_Dolphin')",
                 "path: Watkins cut filename (e.g. 8300604C.wav) -- no call-type / behaviour info"],
)
save_json(s, os.path.join(HERE, "summary.json"))

L = common_md("BEANS Watkins Marine Mammal Sound Database", s)
L += [f"- Duration over unique audio only (dedup by md5, n={len(nodup)}): {fmt_dur(s['duration_unique_audio'])}",
      f"- Sample-rate shortcut: {s['sample_rate_shortcut']}",
      f"- Split overlaps (unique audio shared): {s['split_overlap']}", "",
      "## Labels", "", balance_md(cs),
      "- Species-level only, clip-level, single-label. No call-type, individual, behaviour or location fields.",
      f"- Groups (my annotation): {s['groups_annotated']}",
      "", class_table_md(cs, extra), ""]
open(os.path.join(HERE, "summary.md"), "w").write("\n".join(L))
print("\n".join(L))
