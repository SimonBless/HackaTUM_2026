"""Follow-up checks (read-only) added to summary.json: giant-otter duplicate pairing by S-number,
dog stereo channel identity, birds per-file RMS for the over-represented 'Aegcau_call' label."""
import json, os, re, hashlib
import numpy as np, pandas as pd, soundfile as sf

ROOT = os.path.expanduser("~/datasets/animal-sounds")
OUT = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(OUT, "summary.json")))

# giant otter: pair 'Audio_SNNN_*.wav' (in metadata) with 'Audio SNNN_*.wav' (not in metadata)
p = os.path.join(ROOT, "giant_otter")
files = os.listdir(p)
meta = pd.read_csv(os.path.join(p, "metadata.csv"), usecols=["file_name", "label"])
by_num = {}
for f in files:
    m = re.match(r"Audio[ _]S(\d+)_", f)
    if m:
        by_num.setdefault(m.group(1), []).append(f)
md5 = lambda f: hashlib.md5(open(os.path.join(p, f), "rb").read()).hexdigest()
ident, ndiff, samples_equal, durdiff = 0, 0, 0, []
for f in meta.file_name:
    n = re.match(r"Audio_S(\d+)_", f).group(1)
    alt = [g for g in by_num[n] if g != f]
    assert len(alt) == 1, (f, alt)
    a = alt[0]
    if md5(f) == md5(a):
        ident += 1
    else:
        ndiff += 1
        x, _ = sf.read(os.path.join(p, f)); y, _ = sf.read(os.path.join(p, a))
        durdiff.append(len(y) - len(x))
        samples_equal += int(len(x) == len(y) and np.allclose(x, y))
norm = lambda s: s.str.replace("_", " ").str.lower()
suffix = meta.file_name.str.replace(r"^Audio_S\d+_", "", regex=True).str[:-4]
res["giant_otter"]["duplicates_by_S_number"] = {
    "pairs": int(len(meta)), "identical_md5": ident, "different_md5": ndiff,
    "different_but_sample_identical": samples_equal,
    "len_diff_samples_space_minus_underscore": {"min": int(min(durdiff)) if durdiff else 0,
                                                "max": int(max(durdiff)) if durdiff else 0}}
res["giant_otter"]["label_vs_filename_suffix_mismatch_normalised"] = int((norm(suffix) != norm(meta.label)).sum())
for k in ("space_variant_pairs", "space_variant_identical_md5", "space_variant_dur_diff_s", "space_variant_durations",
          "label_vs_filename_suffix_mismatch"):
    res["giant_otter"].pop(k, None)

# dogs: are the two channels identical? + the unlabelled file
p = os.path.join(ROOT, "dogs")
dm = pd.read_csv(os.path.join(p, "metadata.csv"))
same, close, n = 0, 0, 0
for f in dm.file_name:
    x, _ = sf.read(os.path.join(p, f))
    n += 1
    same += int(np.array_equal(x[:, 0], x[:, 1]))
    close += int(np.corrcoef(x[:, 0], x[:, 1])[0, 1] > 0.99) if x[:, 0].std() > 0 and x[:, 1].std() > 0 else 0
res["dogs"]["stereo_channels_identical"] = same
res["dogs"]["stereo_channels_corr_gt_0.99"] = close
res["dogs"]["stereo_checked"] = n
i = sf.info(os.path.join(p, "Siggy-4-A-4.aif"))
res["dogs"]["unlabelled_file_info"] = {"file": "Siggy-4-A-4.aif", "frames": i.frames, "duration": i.duration}

# birds: RMS of Aegcau_call files vs others (hypothesis: label = argmax of multi-hot, empty rows -> class 0)
p = os.path.join(ROOT, "birds")
bm = pd.read_csv(os.path.join(p, "metadata.csv"))
rms = {f: float(np.sqrt(np.mean(sf.read(os.path.join(p, f))[0] ** 2))) for f in bm.file_name}
bm["rms_dbfs"] = 20 * np.log10(bm.file_name.map(rms) + 1e-12)
g = bm.groupby(bm.label == "Aegcau_call").rms_dbfs.describe()
res["birds"]["rms_dbfs_aegcau_vs_rest"] = {("Aegcau_call" if k else "other"): v.to_dict() for k, v in g.iterrows()}
alpha = sorted(bm.label.str.rsplit("_", n=1).str[0].unique())
res["birds"]["species_codes_sorted"] = alpha
json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps({k: res["giant_otter"][k] for k in ("duplicates_by_S_number", "label_vs_filename_suffix_mismatch_normalised")}, indent=1))
print({k: res["dogs"][k] for k in ("stereo_channels_identical", "stereo_channels_corr_gt_0.99", "stereo_checked", "unlabelled_file_info")})
print(json.dumps(res["birds"]["rms_dbfs_aegcau_vs_rest"], indent=1))
