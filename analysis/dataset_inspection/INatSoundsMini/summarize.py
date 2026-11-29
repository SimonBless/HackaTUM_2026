"""iNatSoundsMini summary. Run after scan.py + hash_audio.py + taxonomy_lookup.py:
  python -I summarize.py
Taxonomy / common names come from EXTERNAL lookups (GBIF, iNaturalist API) stored in
taxonomy_external.csv -- the dataset itself only has a 'label' (scientific binomial)."""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from summarize_lib import *  # noqa

c = load(HERE)
tax = pd.read_csv(os.path.join(HERE, "taxonomy_external.csv"))
# Manual fixes for GBIF misses (homonyms / genus changes); judgement, documented here.
FIX = {"Chloris chloris": dict(gbif_class="Aves", gbif_order="Passeriformes", gbif_family="Fringillidae"),
       "Daptrius chimachima": dict(gbif_order="Falconiformes", gbif_family="Falconidae"),
       "Daptrius chimango": dict(gbif_order="Falconiformes", gbif_family="Falconidae")}
for k, d in FIX.items():
    for col, v in d.items():
        tax.loc[tax.label == k, col] = v
# Reptilia is paraphyletic and absent in the GBIF backbone (it uses Squamata, Crocodylia, Testudines as classes).
tax["tax_class"] = tax.gbif_class.replace({"Squamata": "Reptilia", "Crocodylia": "Reptilia", "Testudines": "Reptilia"})
# For reptiles GBIF puts the order name (Squamata/Crocodylia) in 'class' and leaves order empty.
m = tax.tax_class.eq("Reptilia") & tax.gbif_order.isna()
tax.loc[m, "gbif_order"] = tax.loc[m, "gbif_class"]
c = c.merge(tax, on="label", how="left")
assert c.tax_class.notna().all()

cs = class_stats(c, "label")
tr = c[c.split == "train"]
per_class = (c.drop_duplicates("label").groupby("tax_class").size().rename("n_species").to_frame()
             .join(tr.groupby("tax_class").size().rename("n_clips_train"))
             .join(tr.groupby("tax_class").duration_s.sum().div(3600).round(2).rename("hours_train"))
             .join(c.drop_duplicates("label").groupby("tax_class").gbif_order.nunique().rename("n_orders"))
             .join(c.drop_duplicates("label").groupby("tax_class").gbif_family.nunique().rename("n_families"))
             .sort_values("n_species", ascending=False))
has_inat = "inat_common_name" in tax.columns
genus = c.label.str.split().str[0]
targets = {g: sorted(c.label[genus == g].unique()) for g in
           ["Taeniopygia", "Suricata", "Rousettus", "Pteronura", "Orcinus", "Macaca", "Canis"]}

trcounts = tr.label.value_counts()
lab_extra_cols = ["tax_class", "gbif_order", "gbif_family"] + (["inat_common_name"] if has_inat else [])
L1 = tax.set_index("label")
extra = {k: {col: L1.loc[k, col] if col != "tax_class" else L1.loc[k, "tax_class"] for col in lab_extra_cols}
         for k in cs["counts"]}

s = dict(
    dataset="INatSoundsMini",
    source=dict(hf_repo="mteb/INatSoundsMini", revision="63416d55da8fe9f7043e9396edaa7957cad7950c",
                licence="not stated on HF card; iNatSounds (Chasmai et al., NeurIPS 2024 D&B) recordings carry per-file "
                        "CC0/CC BY/CC BY-NC licences from iNaturalist observers",
                local="~/datasets/INatSoundsMini",
                note="HF card declares only a 'train' split (2048 rows) but test-* shards (2048 rows) are present"),
    schema={k: str(v) for k, v in pd.read_csv(os.path.join(HERE, "clips.csv"), nrows=5).dtypes.items()},
    rows_total=len(c), rows_per_split=c.split.value_counts().sort_index().to_dict(),
    duration_all=dur_stats(c.duration_s), per_split=per_split(c), audio_format=audio_format(c),
    labels=dict({k: v for k, v in cs.items() if k not in ("counts", "counts_by_split")},
                train_counts_distribution=trcounts.value_counts().sort_index().to_dict(),
                note="per-class stats over all 4096 rows (train+test identical); divide by 2 for one split"),
    labels_train_counts_all=trcounts.to_dict(),
    labels_top20_train=trcounts.head(20).to_dict(),
    labels_bottom20_train=trcounts.tail(20).to_dict(),
    taxonomy_source="EXTERNAL: GBIF species/match + manual fixes " + str(list(FIX)) +
                    ("; common names: iNaturalist /v1/taxa" if has_inat else ""),
    per_tax_class=per_class.reset_index().to_dict("records"),
    n_orders=int(c.drop_duplicates("label").gbif_order.nunique()),
    n_families=int(c.drop_duplicates("label").gbif_family.nunique()),
    n_genera=int(genus.nunique()),
    species_per_genus=dict(max=int(c.drop_duplicates("label").assign(g=genus).groupby("g").size().max()),
                           n_genera_with_ge2_species=int((c.drop_duplicates("label").assign(g=genus).groupby("g").size() >= 2).sum())),
    gbif_nonexact_matches=tax[tax.gbif_matchType != "EXACT"][["label", "gbif_matchType", "gbif_species"]].to_dict("records"),
    target_genera=targets,
    duplicates=duplicates(c, "label"),
    split_overlap=[split_overlap(c, "train", "test")],
    text_fields=["label: scientific binomial only (in dataset)",
                 "common names / taxonomy: not in dataset; obtainable externally (done here via GBIF/iNat)"],
)
if has_inat:
    s["inat_lookup"] = dict(n_with_common_name=int(tax.inat_common_name.notna().sum()), n_labels=len(tax),
                            iconic_taxa=tax.inat_iconic_taxon.value_counts(dropna=False).to_dict())
save_json(s, os.path.join(HERE, "summary.json"))
tax.to_csv(os.path.join(HERE, "label_taxonomy.csv"), index=False)

L = common_md("iNatSoundsMini", s)
L += [f"- **train and test are byte-identical** (each of the 2048 unique clips appears once in train and once in test; same labels, same file names). Effective size: 2048 clips, {s['duration_all']['total_hours']/2:.2f} h.",
      f"- {s['source']['note']}", "",
      "## Labels", "",
      f"- Classes: **{cs['n_classes']}** species (column `label`, scientific binomial). Per class in ONE split: "
      f"min {trcounts.min()} / median {trcounts.median():g} / max {trcounts.max()}; classes with >=20: {(trcounts>=20).sum()}, >=100: 0.",
      f"- Distribution of clips/species (train): {s['labels']['train_counts_distribution']}",
      "- Recording-level (weak) labels: one species per (often long) recording, single-label; no call types, no events.",
      f"- Taxonomy ({s['taxonomy_source']}): {s['n_orders']} orders, {s['n_families']} families, {s['n_genera']} genera.", "",
      md_table(s["per_tax_class"], ["tax_class", "n_species", "n_clips_train", "hours_train", "n_orders", "n_families"]), "",
      f"- Target genera present: {targets}",
      f"- GBIF non-exact matches: {s['gbif_nonexact_matches']}", ""]
if has_inat:
    L.append(f"- iNaturalist common names found for {s['inat_lookup']['n_with_common_name']}/{len(tax)} labels.")
L += ["", "### Top 20 species (train counts)", "",
      md_table([dict(label=k, n=v, **extra[k]) for k, v in s["labels_top20_train"].items()], ["label", "n"] + lab_extra_cols),
      "", "### Bottom 20 species (train counts)", "",
      md_table([dict(label=k, n=v, **extra[k]) for k, v in s["labels_bottom20_train"].items()], ["label", "n"] + lab_extra_cols),
      "", "Full per-species table: label_taxonomy.csv; all per-species train counts: summary.json -> labels_train_counts_all.", ""]
open(os.path.join(HERE, "summary.md"), "w").write("\n".join(L))
print("\n".join(L))
