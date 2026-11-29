"""Read-only inspection of ~/datasets/AnimalSpeak/AnimalSpeak_limited.csv. Writes summary.json next to this script."""
import json, os, re
from collections import Counter
from urllib.parse import urlparse
import numpy as np, pandas as pd

ROOT = os.path.expanduser("~/datasets/AnimalSpeak")
OUT = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(ROOT, "AnimalSpeak_limited.csv"), low_memory=False)
r = {"files_in_dir": sorted(os.listdir(ROOT)), "n_rows": int(len(df)), "columns": list(df.columns),
     "dtypes": {c: str(t) for c, t in df.dtypes.items()},
     "null_counts": {c: int(df[c].isna().sum()) for c in df.columns},
     "n_unique": {c: int(df[c].nunique()) for c in df.columns}}
audio_ext = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aif", ".aiff")
r["local_audio_files"] = [f for f in os.listdir(ROOT) if f.lower().endswith(audio_ext)]


def q(s):
    s = np.asarray(s, float)
    return {"min": float(s.min()), "p5": float(np.percentile(s, 5)), "median": float(np.median(s)),
            "mean": float(s.mean()), "p95": float(np.percentile(s, 95)), "max": float(s.max())}


for c in ["caption", "caption2"]:
    w = df[c].fillna("").astype(str).str.split().str.len()
    r[f"{c}_words"] = q(w)
    r[f"{c}_words_hist"] = {str(k): int(v) for k, v in pd.cut(w, [-1, 0, 2, 4, 6, 8, 10, 15, 20, 30, 50, 1e9]).value_counts(sort=False).items()}
# caption equal to bare species name?
cap = df.caption.fillna("").str.strip()
r["caption_equals_common_name"] = int((cap == df.species_common.fillna("").str.strip()).sum())
r["caption_equals_scientific_name"] = int((cap == df.species_scientific.fillna("").str.strip()).sum())
r["caption_template_the_sound_of"] = int(cap.str.match(r"^The sound of (an? )?[^,.]*\.?$").sum())
r["caption_identical_caption2"] = int((df.caption == df.caption2).sum())
r["n_distinct_captions"] = int(df.caption.nunique())

r["source_counts"] = {str(k): int(v) for k, v in df.source.value_counts(dropna=False).items()}
host = df.url.fillna("").map(lambda u: urlparse(u).netloc)
r["url_host_counts"] = {str(k): int(v) for k, v in host.value_counts().head(40).items()}
ext = df.url.fillna("").map(lambda u: os.path.splitext(urlparse(u).path)[1].lower())
r["url_ext_counts"] = {str(k): int(v) for k, v in ext.value_counts().head(20).items()}
r["source_x_host"] = {str(s): {str(h): int(n) for h, n in g.value_counts().head(5).items()} for s, g in host.groupby(df.source)}
r["url_examples_by_source"] = {str(s): g.url.head(3).tolist() for s, g in df.groupby("source")}
r["duplicate_urls"] = int(df.url.duplicated().sum())

sp = df.species_scientific.fillna("").str.strip()
r["n_species_scientific"] = int(sp[sp != ""].nunique())
r["n_species_common"] = int(df.species_common.nunique())
r["scientific_name_word_count"] = {str(k): int(v) for k, v in sp.str.split().str.len().value_counts().items()}
r["n_genera"] = int(sp[sp != ""].str.split().str[0].nunique())
vc = sp.value_counts()
r["top_species"] = {str(k): int(v) for k, v in vc.head(40).items()}
r["species_count_thresholds"] = {f"ge{t}": int((vc >= t).sum()) for t in [1, 5, 20, 100, 1000]}
r["species_per_source"] = {str(s): int(g.species_scientific.nunique()) for s, g in df.groupby("source")}
r["rows_with_recordist"] = int(df.recordist.notna().sum())

# overlap with species in our other local datasets
targets = {"zebra finch": r"Taeniopygia", "meerkat": r"Suricata", "Egyptian fruit bat": r"Rousettus",
           "giant otter": r"Pteronura", "orca": r"Orcinus", "macaque": r"Macaca", "dog": r"Canis (lupus )?familiaris|^Canis lupus$|Canis$"}
common = df.species_common.fillna("")
ov = {}
for k, pat in targets.items():
    msk = sp.str.contains(pat, case=False, regex=True) | common.str.contains(k, case=False, regex=False)
    if k == "dog":
        msk = sp.str.contains(pat, case=False, regex=True) | common.str.fullmatch(r"(Domestic )?[Dd]og")
    ov[k] = {"rows": int(msk.sum()), "species": {f"{a} | {b}": int(n) for (a, b), n in
                                               df[msk].groupby(["species_scientific", "species_common"]).size().items()},
             "sources": {str(a): int(n) for a, n in df[msk].source.value_counts().items()},
             "caption_examples": df[msk].caption.drop_duplicates().head(8).tolist()}
# also any caption mentioning dog / bark
ov["captions_mentioning_dog_or_bark"] = int(df.caption.fillna("").str.contains(r"\b(dog|dogs|bark|barking)\b", case=False).sum())
ov["captions_mentioning_NIPS4B_species_example_robin"] = int(sp.eq("Erithacus rubecula").sum())
r["overlap_with_local_species"] = ov

# call-type vocabulary in captions
terms = ["song", "call", "calls", "calling", "sings", "singing", "alarm", "contact", "flight call", "begging",
         "chorus", "drum", "drumming", "echolocation", "click", "whistle", "trill", "chirp", "chip", "bark", "growl",
         "howl", "hoot", "duet", "territorial", "courtship", "advertisement", "distress", "scold", "mating", "juvenile",
         "female", "male", "background", "in the background", "dawn", "night"]
low = df.caption.fillna("").str.lower()
r["caption_term_counts"] = {t: int(low.str.contains(r"\b" + re.escape(t) + r"\b").sum()) for t in terms}
any_voc = r"\b(song|songs|call|calls|calling|sings|singing|alarm|whistl\w*|trill\w*|chirp\w*|bark\w*|growl\w*|howl\w*|hoot\w*|drum\w*|click\w*|echolocation|duet\w*|chorus)\b"
r["captions_mentioning_any_vocalisation_type"] = int(low.str.contains(any_voc).sum())
r["captions_mentioning_song_or_call"] = int(low.str.contains(r"\b(song|songs|call|calls)\b").sum())
r["captions_specific_call_type"] = int(low.str.contains(r"\b(alarm|contact|flight|begging|territorial|courtship|advertisement|distress|scold\w*|echolocation|mating) call").sum())
r["caption_examples_random"] = df.sample(25, random_state=0)[["caption", "source", "species_common"]].to_dict("records")
r["caption_examples_longest"] = df.loc[low.str.split().str.len().sort_values(ascending=False).index[:8], "caption"].tolist()
r["caption_examples_by_source"] = {str(s): g.caption.sample(min(5, len(g)), random_state=1).tolist() for s, g in df.groupby("source")}
r["first_col_is_index"] = bool((df.iloc[:, 0] == np.arange(len(df))).all())
json.dump(r, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
pass

# ---- follow-up checks ----
idx = df.iloc[:, 0]
r["index_column"] = {"min": int(idx.min()), "max": int(idx.max()), "monotonic": bool(idx.is_monotonic_increasing),
                     "n_missing_ids_in_range": int(idx.max() + 1 - len(df)),
                     "note": "ids up to max present -> 'limited' file appears to be a subset of a larger table"}
r["species_fields_per_source"] = {str(s): {"species_common_nonnull": int(g.species_common.notna().sum()),
                                           "species_scientific_nonnull": int(g.species_scientific.notna().sum()),
                                           "n_species_common": int(g.species_common.nunique()),
                                           "recordist_nonnull": int(g.recordist.notna().sum())}
                                  for s, g in df.groupby("source")}
r["watkins_species_common_counts"] = {str(k): int(v) for k, v in df[df.source == "Watkins"].species_common.value_counts().items()}
r["placeholder_species"] = {str(k): int(v) for k, v in
                            df[df.species_scientific.isin(["Sonus naturalis", "Mystery mystery"])].groupby(["species_scientific", "species_common"]).size().items()}
r["caption_equals_common_name_by_source"] = {str(s): int((g.caption == g.species_common).sum()) for s, g in df.groupby("source")}
r["caption_contains_xc_metadata_sex_lifestage"] = int(low.str.contains(r"sex: |life stage: ").sum())
r["caption_contains_background_sounds_from"] = int(low.str.contains("background sounds from").sum())
kw = {"killer whale": r"\bkiller whales?\b", "orca": r"\borcas?\b", "zebra finch": r"\bzebra finch", "meerkat": r"\bmeerkats?\b",
      "giant otter": r"\bgiant otters?\b", "fruit bat": r"\bfruit bats?\b", "rousette": r"\brousettes?\b",
      "macaque": r"\bmacaques?\b", "dog": r"\b(dog|dogs|puppy|puppies)\b"}
r["caption_keyword_hits"] = {k: {"rows": int(low.str.contains(p).sum()),
                                 "by_source": {str(a): int(b) for a, b in df[low.str.contains(p)].source.value_counts().items()}}
                             for k, p in kw.items()}
r["killer_whale_species_common_rows"] = int((df.species_common == "Killer Whale").sum())
r["killer_whale_caption_examples"] = df[df.species_common == "Killer Whale"].caption.sample(8, random_state=0).tolist()
r["note_meerkat"] = "species_common match 'Meerkat' only hit German 'Brazza-Meerkatze' (De Brazza's monkey) -> 0 true meerkat rows"
r["note_orca_scientific"] = "Watkins rows have no species_scientific; orca is only identifiable via species_common 'Killer Whale'"
json.dump(r, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
print(json.dumps({k: r[k] for k in ["index_column", "species_fields_per_source", "placeholder_species", "caption_equals_common_name_by_source",
                                    "caption_contains_xc_metadata_sex_lifestage", "caption_contains_background_sounds_from",
                                    "caption_keyword_hits", "killer_whale_species_common_rows", "killer_whale_caption_examples"]}, indent=1, default=str))
