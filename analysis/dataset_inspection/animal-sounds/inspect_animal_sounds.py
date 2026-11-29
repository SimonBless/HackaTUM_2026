"""Read-only inspection of ~/datasets/animal-sounds. Writes summary.json next to this script."""
import json, os, re, sys, hashlib
from collections import Counter
import numpy as np, pandas as pd, soundfile as sf

ROOT = os.path.expanduser("~/datasets/animal-sounds")
OUT = os.path.dirname(os.path.abspath(__file__))
AUDIO_EXT = {".wav", ".aif", ".aiff", ".flac", ".mp3"}


def dur_stats(d):
    d = np.asarray(d, float)
    if len(d) == 0:
        return {}
    return {"n": int(len(d)), "min_s": float(d.min()), "p5_s": float(np.percentile(d, 5)),
            "median_s": float(np.median(d)), "mean_s": float(d.mean()),
            "p95_s": float(np.percentile(d, 95)), "max_s": float(d.max()),
            "total_min": float(d.sum() / 60)}


def vc(s):
    return {str(k): int(v) for k, v in s.value_counts(dropna=False).items()}


def class_stats(counts):
    v = np.array(list(counts.values()))
    return {"n_classes": int(len(v)), "ge20": int((v >= 20).sum()), "ge100": int((v >= 100).sum()),
            "min": int(v.min()), "median": float(np.median(v)), "max": int(v.max()),
            "imbalance_max_over_min": float(v.max() / v.min())}


res = {"root": ROOT, "readme_configs_missing_locally": [c for c in ["egyptian_fruit_bat", "zebra_finch"]
                                                         if not os.path.isdir(os.path.join(ROOT, c))]}
for sub in sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d))):
    p = os.path.join(ROOT, sub)
    files = sorted(f for f in os.listdir(p) if os.path.splitext(f)[1].lower() in AUDIO_EXT)
    info, errors = {}, {}
    for f in files:
        try:
            i = sf.info(os.path.join(p, f))
            info[f] = dict(dur=i.duration, sr=i.samplerate, ch=i.channels, fmt=i.format, sub=i.subtype,
                           size=os.path.getsize(os.path.join(p, f)))
        except Exception as e:
            errors[f] = repr(e)
    meta = pd.read_csv(os.path.join(p, "metadata.csv"))
    if "waveform" in meta:
        meta = meta.drop(columns=["waveform"])
    mf = set(meta.file_name)
    r = {"n_audio_files": len(files), "n_metadata_rows": int(len(meta)), "metadata_columns": list(meta.columns),
         "unreadable": errors,
         "extensions": dict(Counter(os.path.splitext(f)[1].lower() for f in files)),
         "audio_not_in_metadata": sorted(set(files) - mf), "metadata_without_audio": sorted(mf - set(files)),
         "duplicate_metadata_filenames": int(meta.file_name.duplicated().sum()),
         "total_bytes": int(sum(v["size"] for v in info.values()))}
    lab = [f for f in files if f in mf and f in info]
    r["durations_all_files"] = dur_stats([info[f]["dur"] for f in info])
    r["durations_labelled_files"] = dur_stats([info[f]["dur"] for f in lab])
    r["sample_rates"] = dict(Counter(str(info[f]["sr"]) for f in info))
    r["channels"] = dict(Counter(str(info[f]["ch"]) for f in info))
    r["formats"] = dict(Counter(f'{info[f]["fmt"]}/{info[f]["sub"]}' for f in info))
    m = meta[meta.file_name.isin(info.keys())].copy()
    m["dur"] = m.file_name.map(lambda f: info[f]["dur"])

    if sub == "birds":
        r["labels_with_separator_chars"] = int(meta.label.astype(str).str.contains(r"[;,| ]").sum())
        r["label_counts"] = vc(meta.label)
        r["label_class_stats"] = class_stats(r["label_counts"])
        sp = meta.label.str.rsplit("_", n=1).str[0]
        ty = meta.label.str.rsplit("_", n=1).str[1]
        r["species_counts"] = vc(sp); r["species_class_stats"] = class_stats(r["species_counts"])
        r["voc_type_counts"] = vc(ty)
        r["species_with_both_call_and_song"] = int((meta.assign(sp=sp, ty=ty).groupby("sp").ty.nunique() > 1).sum())
        r["duration_by_label_type"] = {k: dur_stats(g.dur) for k, g in m.assign(ty=m.label.str.rsplit("_", n=1).str[1]).groupby("ty")}
        r["first_label_alphabetically"] = sorted(meta.label.unique())[0]
    elif sub == "dogs":
        for c in ["name", "context", "age", "weight", "sex", "breed"]:
            r[f"{c}_counts"] = vc(meta[c])
        r["individual_x_context"] = {str(k): {str(kk): int(vv) for kk, vv in row.items()}
                                     for k, row in pd.crosstab(meta.name, meta.context).iterrows()}
        r["context_class_stats"] = class_stats(r["context_counts"])
        r["individual_class_stats"] = class_stats(r["name_counts"])
        r["n_individual_context_pairs"] = int(meta.groupby(["name", "context"]).ngroups)
        # filename pattern Name-session-ContextLetter-...
        letters = meta.file_name.str.extract(r"^[^-]+-[^-]+-([A-Za-z])-")[0]
        r["filename_context_letter_vs_context"] = {str(k): {str(kk): int(vv) for kk, vv in row.items()}
                                                   for k, row in pd.crosstab(letters.fillna("NA"), meta.context).iterrows()}
        r["duration_by_context"] = {k: dur_stats(g.dur) for k, g in m.groupby("context")}
        r["wav_files"] = [f for f in files if f.endswith(".wav")]
    elif sub == "giant_otter":
        r["label_counts"] = vc(meta.label); r["label_class_stats"] = class_stats(r["label_counts"])
        r["metadata_sampling_rate_counts"] = vc(meta["sampling rate"])
        # compare metadata length to actual file length, and underscore vs space copies
        meta_len = dict(zip(meta.file_name, meta["file length (s)"]))
        diffs = [abs(info[f]["dur"] - meta_len[f]) for f in lab]
        r["max_abs_diff_metadata_len_vs_file_s"] = float(max(diffs))
        pairs = []
        for f in lab:
            alt = f.replace("Audio_", "Audio ", 1)
            if alt in info:
                pairs.append((f, alt))
        same_hash = 0
        for a, b in pairs:
            ha = hashlib.md5(open(os.path.join(p, a), "rb").read()).hexdigest()
            hb = hashlib.md5(open(os.path.join(p, b), "rb").read()).hexdigest()
            same_hash += ha == hb
        r["space_variant_pairs"] = len(pairs)
        r["space_variant_identical_md5"] = int(same_hash)
        r["space_variant_dur_diff_s"] = dur_stats([info[b]["dur"] - info[a]["dur"] for a, b in pairs])
        r["space_variant_durations"] = dur_stats([info[b]["dur"] for a, b in pairs])
        r["segment_fraction_of_file"] = dur_stats(((meta["end frame"] - meta["start frame"] + 1) / meta["file length (frames)"]).values)
        r["duration_by_label"] = {k: dur_stats(g.dur) for k, g in m.groupby("label")}
        r["label_vs_filename_suffix_mismatch"] = int((meta.file_name.str.replace(r"^Audio_S\d+_", "", regex=True)
                                                       .str[:-4].str.lower() != meta.label.str.lower()).sum())
    elif sub == "macaque":
        r["label_counts"] = vc(meta.label); r["label_class_stats"] = class_stats(r["label_counts"])
        r["split_counts"] = vc(meta.split)
        r["label_x_split"] = {str(k): {str(kk): int(vv) for kk, vv in row.items()}
                              for k, row in pd.crosstab(meta.label, meta.split).iterrows()}
        r["filename_prefix_equals_label"] = int((meta.file_name.str.extract(r"^([A-Za-z]+)")[0] == meta.label).sum())
        m["sr"] = m.file_name.map(lambda f: info[f]["sr"])
        r["label_x_samplerate"] = {str(k): {str(kk): int(vv) for kk, vv in row.items()}
                                   for k, row in pd.crosstab(m.label, m.sr).iterrows()}
        r["duration_by_label"] = {k: dur_stats(g.dur) for k, g in m.groupby("label")}
    elif sub == "orca":
        r["label_counts"] = vc(meta.label); r["label_class_stats"] = class_stats(r["label_counts"])
        r["duration_by_label"] = {k: dur_stats(g.dur) for k, g in m.groupby("label")}
    res[sub] = r
    print(sub, "done", len(files), file=sys.stderr)

json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()
      if kk in ("n_audio_files", "n_metadata_rows", "durations_all_files", "sample_rates", "audio_not_in_metadata",
                "metadata_without_audio", "unreadable")}) for k, v in res.items()}, indent=1))
