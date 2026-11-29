"""Per-dataset sources for audio_pipeline.wds: each function yields items ({raw|file|zip, t0?, t1?, meta}) and has a
NOTES dict entry that ends up in info.json.

Rule for every dataset: one sample = one published audio file (whole, native quality). Time-stamped annotations
inside a file become `events`. The label describing behaviour / emission context is renamed to `behavior_label`;
everything else the dataset publishes per file is kept in `original`.
"""

import csv
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml

from hackatum.paths import DATASETS, MANIFESTS, REPO_ROOT, WORK
from audio_pipeline.wds import safe_key, sample_meta

CLASS_NAMES = yaml.safe_load((REPO_ROOT / "configs" / "class_names.yaml").read_text())


def class_name(dataset: str, code: str) -> str:
    c = CLASS_NAMES.get(dataset, {}).get("classes", {}).get(code)
    return c["name"] if c else code


def experiment_clips(dataset: str) -> dict[str, list[dict]]:
    """Manifest clips of this repo, keyed by the part of `source` after the first ':' (zip member, parquet file
    name or relative path)."""
    p = MANIFESTS / f"{dataset}.parquet"
    if not p.exists():
        return {}
    m = pd.read_parquet(p)
    t0 = m["win_t0"] if "win_t0" in m else pd.Series(0.0, index=m.index)
    out = defaultdict(list)
    for src, cid, split, a, d in zip(m.source, m.clip_id, m.split, t0.fillna(0.0), m.duration_s):
        out[src.split(":", 1)[-1]].append(dict(clip_id=cid, split=split, t0=round(float(a), 6),
                                               t1=round(float(a) + float(d), 6)))
    return out


def _parquet_rows(files, audio_col="audio", columns=None):
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g, columns=columns).to_pylist():
                yield Path(f).name, r, r[audio_col]


def _drop(d: dict, *keys) -> dict:
    return {k: v for k, v in d.items() if k not in keys}


NOTES: dict[str, dict] = {}

# ------------------------------------------------------------------ ESC-50
NOTES["esc50"] = dict(
    source="HF ashraq/esc50 parquet snapshot (all 2,000 clips, 5 s)",
    labels="sound class -> species for the animal classes (is_animal), behavior_label null (ESC-50 has no "
           "behaviour labels). Published 5-fold split is in original.fold; split null.",
    caveat="CLAP models were trained on ESC-50 (contaminated).")


def esc50():
    clips = experiment_clips("esc50")
    animal = set()
    mp = MANIFESTS / "esc50.parquet"
    if mp.exists():
        m = pd.read_parquet(mp)
        animal = set(m.loc[m.is_animal, "species"])
    for fname, r, a in _parquet_rows(sorted((DATASETS / "esc50" / "data").glob("*.parquet"))):
        name = r["filename"]
        yield dict(raw=a["bytes"], meta=sample_meta(
            safe_key(name[:-4]), "esc50", f"{fname}:{name}", species=r["category"] if r["category"] in animal else None,
            original=dict(_drop(r, "audio"), category=r["category"]), experiment_clips=clips.get(name)))


# ------------------------------------------------------------------ zebra finch
NOTES["zebra_finch"] = dict(
    source="Elie & Theunissen zebra finch library: ChickVocalizations.zip + AdultVocalizations.zip, every .wav",
    labels="behavior_label = call-type name (configs/class_names.yaml), kind call_type; codes in "
           "behavior_label_raw. caller_id = bird id (raw in original.bird_raw; Unknown* birds -> null). Files whose "
           "name does not parse keep behavior_label null.",
    audio="stereo files keep both channels (two different microphones); the experiment manifests use channel 0.",
    caveat="48 exact-duplicate audio pairs exist in the release (kept here, dropped in the experiment manifest).")


def zebra_finch():
    from hackatum.datasets.zebra_finch import BIRD_FIX, ZIPS, parse_name

    clips = experiment_clips("zebra_finch")
    src = DATASETS / "zebra_finch" / "raw"
    for age, zname in ZIPS:
        with zipfile.ZipFile(src / zname) as z:
            names = [i.filename for i in z.infolist() if i.filename.lower().endswith(".wav")
                     and "__MACOSX" not in i.filename]
        for n in sorted(names):
            p = parse_name(n) or {}
            bird = BIRD_FIX.get(p.get("bird_raw"), p.get("bird_raw"))
            code = p.get("call_type")
            yield dict(zip=(str(src / zname), n), meta=sample_meta(
                safe_key(f"{age}_{n.rsplit('/', 1)[-1][:-4]}"), "zebra_finch", f"{zname}:{n}",
                species="zebra finch", behavior_label=class_name("zebra_finch", code) if code else None,
                behavior_label_kind="call_type" if code else None, behavior_label_raw=p.get("vt_raw"),
                caller_id=None if not bird or bird.startswith("Unknown") else bird,
                original=dict(age=age, **{k: v for k, v in p.items() if k != "call_type"}, call_type_code=code),
                experiment_clips=clips.get(n)))


# ------------------------------------------------------------------ MeerKAT
NOTES["meerkat"] = dict(
    source="MeerKAT_10s_2024-06-12.zip (animal2vec release): all 384,592 ten-second 8 kHz clips",
    labels="labels are time-stamped -> `events` ({t0, t1, label, label_raw, kind, focal, lbl_cat}); behavior_label "
           "null at sample level. Event kinds: call_type (cc sn soc al agg mo ld oth), non_vocal (eating = chewing), "
           "technical (synch, beep). Clips without events are NOT annotated, not necessarily silent.",
    caveat="alarm/aggression call classes are call types; they do not by themselves establish observed behaviour.")
MEERKAT_KIND = {"eating": "non_vocal", "synch": "technical", "beep": "technical"}


def meerkat():
    from hackatum.datasets.meerkat import ZIP, zip_prefix

    clips = experiment_clips("meerkat")
    ev = pd.read_parquet(WORK / "index" / "meerkat_events.parquet")
    cl = pd.read_parquet(WORK / "index" / "meerkat_clips.parquet")
    events = defaultdict(list)
    for s, lb, cat, foc, a, b in zip(ev.src, ev.lbl, ev.lbl_cat, ev.foc, ev.t0, ev.t1):
        events[s].append(dict(t0=round(float(a), 6), t1=round(float(b), 6), label=class_name("meerkat", lb),
                              label_raw=lb, kind=MEERKAT_KIND.get(lb, "call_type"), focal=int(foc),
                              lbl_cat=int(cat)))
    prefix = zip_prefix(ZIP)
    for cid in sorted(cl.src):
        member = f"{prefix}wav/08000Hz/{cid}.wav"
        e = sorted(events.get(cid, []), key=lambda x: x["t0"])
        yield dict(zip=(str(ZIP), member), meta=sample_meta(
            safe_key(cid), "meerkat", f"{ZIP.name}:{member}", species="meerkat",
            behavior_label_kind="call_type" if e else None, events=e, original=dict(annotated=bool(e)),
            experiment_clips=clips.get(member)))


# ------------------------------------------------------------------ Watkins (BEANS)
NOTES["watkins"] = dict(
    source="HF DBD-research-group/beans_watkins parquet snapshot; one sample per distinct file name (files that "
           "occur in several BEANS splits are written once, all splits listed in original.beans_splits)",
    labels="species = BEANS label; behavior_label null. 25 files carry two species labels in BEANS: species null, "
           "both labels in original.labels.",
    caveat="recordings from one tape can fall in different BEANS splits.")


def watkins():
    clips = experiment_clips("watkins")
    files = sorted((DATASETS / "beans_watkins" / "data").glob("*.parquet"))
    info = defaultdict(lambda: dict(labels=set(), splits=set()))
    for f in files:
        t = pq.ParquetFile(f).read(columns=["label", "path"]).to_pandas()
        for lab, p in zip(t.label, t.path):
            info[p["path"]]["labels"].add(lab)
            info[p["path"]]["splits"].add(f.name.split("-")[0])
    seen = set()
    for fname, r, a in _parquet_rows(files, audio_col="path"):
        name = a["path"]
        if name in seen:
            continue
        seen.add(name)
        labs, splits = sorted(info[name]["labels"]), sorted(info[name]["splits"])
        yield dict(raw=a["bytes"], meta=sample_meta(
            safe_key(name.rsplit(".", 1)[0]), "watkins", f"{fname}:{name}",
            split=splits[0] if len(splits) == 1 else "multiple", species=labs[0] if len(labs) == 1 else None,
            original=dict(labels=labs, beans_splits=splits), experiment_clips=clips.get(name)))


# ------------------------------------------------------------------ animal-sounds
NOTES["animal_sounds"] = dict(
    source="HF animal-sounds collection, parts birds (NIPS4B), dogs, giant_otter, macaque, orca (every file)",
    labels="dogs: behavior_label = recording context (aggression / disturbance / isolation / play ...), kind context, "
           "caller_id = dog name. giant_otter: behavior_label = call type. orca: behavior_label = published label, "
           "kind call_type. macaque: caller_id = individual (no behaviour label). birds: NIPS4B species_calltype "
           "label in original.label, species code in species, behavior_label null.",
    audio="giant otter metadata's waveform column is dropped (it duplicates the audio).")
ANIMAL_SPECIES = {"dogs": "dog", "giant_otter": "giant otter", "macaque": "rhesus macaque", "orca": "orca"}


def animal_sounds():
    clips = experiment_clips("animal_sounds")
    root = DATASETS / "animal-sounds"
    for part in ("birds", "dogs", "giant_otter", "macaque", "orca"):
        meta = pd.read_csv(root / part / "metadata.csv")
        if "waveform" in meta:
            meta = meta.drop(columns="waveform")
        for r in meta.to_dict("records"):
            fn = r["file_name"]
            path = root / part / fn
            if not path.exists():
                continue
            kw = dict(species=ANIMAL_SPECIES.get(part))
            if part == "dogs":
                kw.update(behavior_label=r["context"], behavior_label_kind="context", behavior_label_raw=r["context"],
                          caller_id=r["name"])
            elif part in ("giant_otter", "orca"):
                kw.update(behavior_label=str(r["label"]).strip(), behavior_label_kind="call_type",
                          behavior_label_raw=r["label"])
            elif part == "macaque":
                kw.update(caller_id=r["label"], split=r.get("split"))
            else:
                kw.update(species=str(r["label"]).split("_")[0])
            yield dict(file=str(path), meta=sample_meta(
                safe_key(f"{part}_{fn}"), "animal_sounds", f"{part}/{fn}",
                original=dict(part=part, **r), experiment_clips=clips.get(f"{part}/{fn}"), **kw))


# ------------------------------------------------------------------ iNatSoundsMini
NOTES["inat_mini"] = dict(
    source="HF mteb/INatSoundsMini parquet snapshot. Its train and test shards hold the same 2,048 recordings "
           "(byte-identical), so each recording is written once; split null, original.hf_splits lists both.",
    labels="species = iNat label (weak: one species per recording); behavior_label null.")


def inat_mini():
    clips = experiment_clips("inat_mini")
    files = sorted((DATASETS / "INatSoundsMini" / "data").glob("*.parquet"))
    splits = defaultdict(set)
    for f in files:
        for a in pq.read_table(f, columns=["audio"]).column(0).to_pylist():
            splits[a["path"]].add(f.name.split("-")[0])
    seen = set()
    for fname, r, a in _parquet_rows(files):
        name = a["path"]
        if name in seen:
            continue
        seen.add(name)
        sp = sorted(splits[name])
        yield dict(raw=a["bytes"], meta=sample_meta(
            safe_key(name.rsplit(".", 1)[0]), "inat_mini", f"{fname}:{name}", split=sp[0] if len(sp) == 1 else None,
            species=r["label"], original=dict(hf_splits=sp), experiment_clips=clips.get(name)))


# ------------------------------------------------------------------ CatMeows
NOTES["catmeows"] = dict(
    source="CatMeows (Ludovico et al. 2021), HF mirror zeddez/CatMeows of Zenodo 10.5281/zenodo.4008297: "
           "dataset.zip (440 meows) + extras.zip (other vocalisations and uncut sequences)",
    labels="behavior_label = emission context from the file name (brushing / waiting for food / isolation in an "
           "unfamiliar environment), kind context; caller_id = cat id. Breed, sex, owner, session, counter in "
           "original. extras: original.part = 'extras' (not meows, or uncut sequences).")
CAT_CONTEXT = {"B": "brushing", "F": "waiting for food", "I": "isolation in an unfamiliar environment"}
CAT_BREED = {"MC": "Maine Coon", "EU": "European Shorthair"}
CAT_SEX = {"FI": "female, intact", "FN": "female, neutered", "MI": "male, intact", "MN": "male, neutered"}


def catmeows():
    root = DATASETS / "catmeows"
    for part, zname in (("meows", "dataset.zip"), ("extras", "extras.zip")):
        with zipfile.ZipFile(root / zname) as z:
            names = sorted(n for n in z.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n)
        for n in names:
            stem = n.rsplit("/", 1)[-1][:-4]
            m = re.match(r"([BFI])_([A-Z0-9]+)_([A-Z]{2})_([A-Z]{2})_([A-Z0-9]+)_(\d)(\d+)", stem)
            orig = dict(part=part, folder=n.rsplit("/", 1)[0])
            kw = {}
            if m:
                c, cat, breed, sex, owner, sess, cnt = m.groups()
                orig.update(cat_id=cat, breed=CAT_BREED.get(breed, breed), sex=CAT_SEX.get(sex, sex), owner_id=owner,
                            session=int(sess), counter=int(cnt))
                kw = dict(behavior_label=CAT_CONTEXT[c], behavior_label_kind="context", behavior_label_raw=c,
                          caller_id=cat)
            yield dict(zip=(str(root / zname), n), meta=sample_meta(
                safe_key(f"{part}_{stem}"), "catmeows", f"{zname}:{n}", species="domestic cat", original=orig, **kw))


# ------------------------------------------------------------------ Soundwel
NOTES["soundwel"] = dict(
    source="SoundWel pig vocalisations (Briefer et al. 2022), HF mirror oliveirabruno01/soundwel-pig-vocalizations; "
           "the `raw` parquet holds all 6,887 calls",
    labels="behavior_label = 'Context Category' (17 values), kind context; the finer 'Context' (18), valence, call "
           "type and the acoustic parameters are in original. split = mirror's train/test membership (null for the "
           "rest).")


def soundwel():
    d = DATASETS / "soundwel" / "data"
    split = {}
    for s in ("train", "test"):
        for n in pq.read_table(d / f"{s}-00000-of-00001.parquet", columns=["Audio Filename"]).column(0).to_pylist():
            split[n] = s
    for fname, r, a in _parquet_rows([d / "raw-00000-of-00001.parquet"]):
        name = r["Audio Filename"]
        yield dict(raw=a["bytes"], meta=sample_meta(
            safe_key(name.rsplit(".", 1)[0]), "soundwel", f"{fname}:{name}", split=split.get(name),
            species="domestic pig", behavior_label=r["Context Category"], behavior_label_kind="context",
            behavior_label_raw=r["Context Category"], original=_drop(r, "audio", "spectrogram")))


# ------------------------------------------------------------------ Barkopedia activity
NOTES["barkopedia_activity"] = dict(
    source="Barkopedia Dog Activity & Environment challenge data (HF ArlingtonCL2/Barkopedia_Dog_Act_Env)",
    labels="behavior_label = activity (e.g. begging for food, playing, seeking attention, alert, rest), kind "
           "activity; environment in original.environment. test split has no labels yet.",
    caveat="clips come from online videos; audit overlap with dog-model pretraining videos (Dog2vec).")


def barkopedia_activity():
    root = DATASETS / "barkopedia_activity"
    labels = {}
    for split, csvp in (("train", root / "train" / "train_label.csv"), ("validation", root / "validation" /
                                                                       "valid_labels.csv")):
        for r in pd.read_csv(csvp).to_dict("records"):
            labels[(split, r["audio_id"])] = r
    zips = [("train", root / "train" / "split1.zip"), ("train", root / "train" / "split2.zip"),
            ("validation", root / "validation" / "valid_audios.zip"), ("test", root / "test" / "test.zip")]
    for split, zp in zips:
        with zipfile.ZipFile(zp) as z:
            names = sorted(n for n in z.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n)
        for n in names:
            aid = n.rsplit("/", 1)[-1][:-4]
            r = labels.get((split, aid), {})
            act = r.get("activity")
            yield dict(zip=(str(zp), n), meta=sample_meta(
                safe_key(f"{split}_{aid}"), "barkopedia_activity", f"{zp.relative_to(root)}:{n}", split=split,
                species="dog", behavior_label=act, behavior_label_kind="activity" if act else None,
                behavior_label_raw=act, original=dict(audio_id=aid, environment=r.get("environement"))))


# ------------------------------------------------------------------ DogSpeak
NOTES["dogspeak"] = dict(
    source="DogSpeak (HF ArlingtonCL2/DogSpeak_Dataset, Interspeech/ACM MM 2025): 77,202 bark sequences of 156 dogs "
           "of 5 breeds (chihuahua, German shepherd, husky, pitbull, shiba inu), cut from online videos",
    labels="no behaviour labels: behavior_label is null. caller_id = dog id (dog_<n>; the folders dog_7a / dog_7b "
           "are one dog); breed and sex in original.",
    caveat="same lab and video pool as Barkopedia and the Dog2vec pretraining data: audit overlap before calling "
           "one of them unseen. Some dogs also appear in the lab's CATVD dataset.")


def dogspeak():
    root = DATASETS / "dogspeak"
    files = {p.name: p for p in (root / "dogspeak_released").glob("*/*.wav")}
    meta = pd.read_csv(root / "metadata.csv")
    missing = sorted(set(meta.filename) - set(files))
    if missing:
        raise FileNotFoundError(f"dogspeak: {len(missing)} files of metadata.csv are not on disk, e.g. {missing[:3]}")
    for r in meta.to_dict("records"):
        p = files[r["filename"]]
        yield dict(file=str(p), meta=sample_meta(
            safe_key(r["filename"][:-4]), "dogspeak", str(p.relative_to(root)), species="dog",
            caller_id=r["dog_id"], original=dict(breed=r["breed"], sex=r["sex"], folder=p.parent.name)))


# ------------------------------------------------------------------ DSWP (sperm whale codas)
NOTES["dswp"] = dict(
    source="Dominica Sperm Whale Project public coda release (HF orrp/DSWP, with the WhAM paper, NeurIPS 2025): "
           "1,501 clips with at least one coda each, about 45 minutes, recorded 2005-2018 off Dominica",
    labels="none: the release has no per-file metadata (no coda type, whale, unit or recording system). "
           "behavior_label and caller_id are null.",
    caveat="one vocal clan and region; isolated snippets without behavioural context. WhAM was fine-tuned on "
           "this data.")


def dswp():
    root = DATASETS / "dswp"
    files = sorted(root.glob("*.wav"), key=lambda p: int(p.stem))
    for p in files:
        yield dict(file=str(p), meta=sample_meta(safe_key(f"coda_{int(p.stem):04d}"), "dswp", p.name,
                                                 species="sperm whale", original=dict(file_number=int(p.stem))))


# ------------------------------------------------------------------ OpenWhistle pretraining audio (bottlenose dolphin)
NOTES["openwhistle"] = dict(
    source="OpenWhistle-Pretraining (HF dolphinteam/OpenWhistle-Pretraining): 31,780 unlabelled 96 kHz segments "
           "(114 h) of bottlenose dolphin recordings, splits train / validation as published",
    labels="none (the dataset is for self-supervised pretraining). original holds start_time, end_time, duration, "
           "year and hydrophone of the segment.",
    caveat="the OpenWhistle wav2vec2 model was pretrained on exactly this audio; segments are cut from longer "
           "recordings, so neighbouring segments are not independent.")


def openwhistle():
    root = DATASETS / "openwhistle" / "data"
    for split in ("train", "validation"):
        files = sorted(root.glob(f"{split}-*.parquet"))
        last, i = None, 0
        for fname, r, a in _parquet_rows(files):
            i = i + 1 if fname == last else 0
            last = fname
            part = fname.split("-")[1]
            yield dict(raw=a["bytes"], meta=sample_meta(
                safe_key(f"{split}_{part}_{i:04d}"), "openwhistle", f"{fname}:{i}", split=split,
                species="bottlenose dolphin", original=dict(_drop(r, "audio"), audio_path=a.get("path"))))


# ------------------------------------------------------------------ BEANS-Next t2-behavior
NOTES["beans_next_t2_behavior"] = dict(
    source="BEANS-Next (HF EarthSpeciesProject/BEANS-Next) task t2-behavior only: 1,167 multiple-choice examples, "
           "one clip each (already cropped by BEANS-Next)",
    labels="behavior_label = text of the correct option (e.g. Song, Alarm call, Begging call, Flight call, "
           "No vocalization / silent); kind call_type for 'vocalization' questions, activity for 'behavior' "
           "questions. species parsed from the question (null if it does not parse). Question, options and "
           "provenance in original.",
    caveat="mixes behavioural context with call types and spans taxa; filter on species / source for birds.")


def beans_next_t2_behavior():
    root = DATASETS / "beans_next_t2_behavior"
    meta = pd.read_parquet(root / "t2-behavior.parquet")
    for r in meta.to_dict("records"):
        q, ans = r["messages"][0]["content"], r["messages"][1]["content"].strip()
        opts = dict(re.findall(r"([a-z])\) ([^,]+?)(?:,|$)", q.split("Options:")[-1].strip()))
        answer = opts.get(ans.strip(").").lower(), ans)
        qline = q.split("\n")[1] if "\n" in q else q
        m = re.search(r"\bthe (.+?) (?:producing|making|doing|in this|exhibiting|engaged)", qline)
        kind = "activity" if "behavio" in qline.lower() else "call_type"
        path = r["audio_paths"][0]
        orig = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items() if k not in ("messages",)}
        orig.update(question=q, answer=ans, options=opts)
        yield dict(file=str(root / "test" / path), meta=sample_meta(
            safe_key(r["id"]), "beans_next_t2_behavior", f"test/{path}", split="test",
            species=m[1] if m else None, behavior_label=answer, behavior_label_kind=kind, behavior_label_raw=ans,
            original=orig))


# ------------------------------------------------------------------ Egyptian fruit bat
NOTES["egyptian_fruit_bat"] = dict(
    source="Prat et al. 2017 Egyptian fruit bat vocalisations (figshare), 250 kHz; only the 87,986 files that have "
           "annotations (Annotations.csv) are included",
    labels="events = Annotations.csv rows (t0/t1 from Start/End sample, context, emitter, addressee, pre/post "
           "actions as published codes). behavior_label = context name when all rows of the file agree (else null), "
           "kind context. caller_id = emitter when positive (negative = pair known, role uncertain; 0 = unknown). "
           "original.voiced_segments = FileInfo voice start/end samples.",
    caveat="audio is 250 kHz; most encoders need resampling or time expansion. Context codes 0 Unknown, "
           "11 General and 12 Sleeping are weak behaviour labels.")
BAT_CONTEXT = {0: "unknown", 1: "separation", 2: "biting", 3: "feeding", 4: "fighting", 5: "grooming",
               6: "isolation", 7: "kissing", 8: "landing", 9: "mating protest", 10: "threat-like", 11: "general",
               12: "sleeping"}


def egyptian_fruit_bat():
    raw = DATASETS / "egyptian_fruit_bat" / "raw"
    sr = 250_000
    ann = pd.read_csv(raw / "Annotations.csv")
    by_file = defaultdict(list)
    for r in ann.to_dict("records"):
        by_file[int(r["FileID"])].append(r)
    with open(raw / "FileInfo.csv") as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            fid = int(row[0])
            if fid not in by_file:
                continue
            segs = [int(x) for x in row[6:] if x.strip()]
            rows = by_file[fid]
            events = [dict(t0=round((r["Start sample"] - 1) / sr, 6), t1=round(r["End sample"] / sr, 6),
                           label=BAT_CONTEXT.get(int(r["Context"]), str(r["Context"])), label_raw=int(r["Context"]),
                           kind="context", emitter=int(r["Emitter"]), addressee=int(r["Addressee"]),
                           emitter_pre_action=int(r["Emitter pre-vocalization action"]),
                           addressee_pre_action=int(r["Addressee pre-vocalization action"]),
                           emitter_post_action=int(r["Emitter post-vocalization action"]),
                           addressee_post_action=int(r["Addressee post-vocalization action"])) for r in rows]
            ctx = {e["label_raw"] for e in events}
            emitters = {e["emitter"] for e in events if e["emitter"] > 0}
            name, folder = row[2], row[3]
            yield dict(zip=(str(raw / f"{folder}.zip"), name), meta=sample_meta(
                safe_key(f"{fid}"), "egyptian_fruit_bat", f"{folder}.zip:{name}", species="Egyptian fruit bat",
                behavior_label=BAT_CONTEXT.get(next(iter(ctx))) if len(ctx) == 1 else None,
                behavior_label_kind="context", behavior_label_raw=next(iter(ctx)) if len(ctx) == 1 else None,
                caller_id=str(next(iter(emitters))) if len(emitters) == 1 else None, events=events,
                original=dict(file_id=fid, treatment=int(row[1]), file_name=name, folder=folder,
                              recording_channel=row[4], recording_time=row[5],
                              voiced_segments=[[segs[i], segs[i + 1]] for i in range(0, len(segs), 2)])))


# ------------------------------------------------------------------ Goat Bleatings
NOTES["goat_bleatings"] = dict(
    source="VOCAPRA goat bleatings (Ntalampiras et al. 2023), Zenodo 10.5281/zenodo.7530400: goat_bleatings.zip, "
           "every .wav (2 s clips from four farms, recorded over a year)",
    labels="behavior_label = emission context from the folder name (feed distribution, heat, injury or death, "
           "mother-kid reunion, mother-kid separation, parturition, presence of unknown visitors, social "
           "isolation), kind context; split = the release's training / testing folder.")


def goat_bleatings():
    zp = DATASETS / "goat_bleatings" / "goat_bleatings.zip"
    with zipfile.ZipFile(zp) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n)
    for n in names:
        split, context, fname = n.split("/")[-3:]
        yield dict(zip=(str(zp), n), meta=sample_meta(
            safe_key(f"{split}_{fname.rsplit('.', 1)[0]}"), "goat_bleatings", f"{zp.name}:{n}", split=split,
            species="domestic goat", behavior_label=context.lower(), behavior_label_kind="context",
            behavior_label_raw=context, original=dict(file_name=fname)))


# ------------------------------------------------------------------ DOLPHINFREE
NOTES["dolphinfree"] = dict(
    source="DOLPHINFREE (Lehnhoff et al. 2025, ESSD), Zenodo 15681697 v3: DOLPHINFREE_public.zip, every .wav of "
           "Single_hydrophone/Audio_data (icListen, 1 ch, 1-min files, 2020-2022) and Tetra/Audio_data (4-hydrophone "
           "compact array, 4 ch, ~1-2 min files, 2021-2022). Whole files at native rate / channels / bit depth.",
    labels="Visual_observation/<year>_observations.xlsx has one row per audio file (column audio_file; matched by "
           "file name, and by device + datetime_utc for the one 2020 row whose audio_file is a typo: "
           "SCW1807_20200712_134900 -> SCW1807_20200712_135500, see original.observation_match). Each row gives the "
           "observed group's behaviour as percentages over the file (percent_travelling / foraging / socialising / "
           "milling / attracted; sum 100). behavior_label = that state when one state has 100 % (kind "
           "behavioural_state; raw = sheet column name); mixed rows keep behavior_label null and the percentages in "
           "original.behaviour_percent (+ original.dominant_behaviour). The sheet has no times inside a file, so "
           "there are no behavioural_state events. Rows with all percentages 0 / empty (lunch breaks, Tetra test "
           "day 2021-07-08: 'no visual observation') keep behavior_label null and species null. All other sheet "
           "columns (signal emitted by the beacon -> signal_codes.txt, activation_sequence before/during/after/"
           "control, fishing net, group size, distance, clustering, direction, speed, diving time, notes) are in "
           "original.observation. events = PyAVA whistle contours (Single_hydrophone only; Tetra has none): kind "
           "whistle_contour, t0/t1 = first/last contour point, f_min_hz / f_max_hz, n_points, label_raw = PyAVA "
           "contour id (point lists dropped). original.whistle_annotated = whether a contour file exists; an "
           "empty contour file means no whistle was annotated, not necessarily silence.",
    species="short-beaked common dolphin, except Single_hydrophone 2020-07-14 from 08:56 on ('Bottlenose dolphins "
            "(tursiops truncatus) for the rest of the day') -> common bottlenose dolphin.",
    audio="Single hydrophone 512 kHz; Tetra sample rates vary between files (see info.json sample_rates). README: "
          "use a high-pass filter (surface noise: waves, rain, engines, deployment); Tetra 2022 channel 1 has "
          "electrostatic build-up. Tetra hydrophone coordinates (m) in original.hydrophone_coordinates_m.",
    caveat="labels describe the visually observed GROUP during that minute, not a single caller; behaviour "
           "percentages may refer to the share of individuals (or time) per state (not defined in the README). "
           "Recordings were made during playback experiments: the beacon's own signals (DOL*, DC*, NDN, RNQ, Orca, "
           "DDD) may be audible when activation_sequence = during. Tetra recordings overlap in time with the single "
           "hydrophone (same groups, ID_group).")
DOLPHIN_STATES = {"percent_travelling": "travelling", "percent_foraging": "foraging",
                  "percent_socialising": "socialising", "percent_milling": "milling",
                  "percent_attracted": "attraction to the boat"}


def _dolphin_stamp(dev: str, name: str):
    """Recording start from the file name -> (UTC timestamp, as-written string)."""
    if dev == "Single_hydrophone":  # SCW1807_20200711_082400.wav (UTC, matches datetime_utc)
        m = re.search(r"_(\d{8}_\d{6})\.wav$", name)
        return (pd.to_datetime(m[1], format="%Y%m%d_%H%M%S"), m[1]) if m else (None, None)
    m = re.match(r"(\d{8}_\d{6})UTC\+2", name)  # 20210708_191011UTC+2_V12.wav (local UTC+2)
    return (pd.to_datetime(m[1], format="%Y%m%d_%H%M%S") - pd.Timedelta(hours=2), m[1]) if m else (None, None)


def _dolphin_value(v):
    if isinstance(v, str):
        return v.strip() or None
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if v is None or pd.isna(v):
        return None
    v = v.item() if hasattr(v, "item") else v
    return int(v) if isinstance(v, float) and v.is_integer() else v


def dolphinfree():
    import io
    import json

    zp = DATASETS / "dolphinfree" / "DOLPHINFREE_public.zip"
    with zipfile.ZipFile(zp) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".wav"))
        contours = {n.rsplit("/", 1)[-1][:-len("-contours.json")]: json.loads(z.read(n))
                    for n in z.namelist() if n.endswith("-contours.json")}
        obs, coords = {}, {}
        for n in sorted(z.namelist()):
            parts = n.split("/")
            if n.endswith(".xlsx") and parts[2] == "Visual_observation":
                df = pd.read_excel(io.BytesIO(z.read(n)))
                df["datetime_utc"] = pd.to_datetime(df["datetime_utc"])
                for r in df.to_dict("records"):
                    r["sheet"] = parts[-1]
                    obs[(parts[1], r["audio_file"])] = r
            elif n.endswith(".csv") and parts[2] == "Hydro_coordinates":
                c = pd.read_csv(io.BytesIO(z.read(n)))
                c = c[[k for k in c if k.startswith("Hydro")]]
                coords[re.search(r"(\d{4})", parts[-1])[1]] = dict(file=parts[-1], **{k: [round(float(v), 6) for v in
                                                                                         c[k]] for k in c})
    by_time = {(dev, r["datetime_utc"]): r for (dev, _), r in obs.items()}
    for n in names:
        dev, fname = n.split("/")[1], n.rsplit("/", 1)[-1]
        stem = fname[:-4]
        t_utc, stamp = _dolphin_stamp(dev, fname)
        r, match = obs.get((dev, fname)), "audio_file"
        if r is None and dev == "Single_hydrophone" and t_utc is not None:
            r, match = by_time.get((dev, t_utc)), "datetime_utc"
        if r is None:
            match = None
        pct = {k: float(r[k]) for k in DOLPHIN_STATES if r and pd.notna(r.get(k))} if r else {}
        observed = sum(pct.values()) > 0
        full = [k for k, v in pct.items() if v >= 100]
        state = full[0] if observed and len(full) == 1 else None
        species = None
        if observed:
            bottlenose = (dev == "Single_hydrophone" and t_utc is not None
                          and pd.Timestamp("2020-07-14 08:56") <= t_utc < pd.Timestamp("2020-07-15"))
            species = "common bottlenose dolphin" if bottlenose else "short-beaked common dolphin"
        events = []
        for cid, pts in (contours.get(stem) or {}).items():
            if not pts:
                continue
            ts, fs = [p[0] for p in pts], [p[1] for p in pts]
            events.append(dict(t0=round(min(ts), 6), t1=round(max(ts), 6), label="whistle", label_raw=str(cid),
                               kind="whistle_contour", f_min_hz=round(min(fs), 1), f_max_hz=round(max(fs), 1),
                               n_points=len(pts)))
        events.sort(key=lambda e: e["t0"])
        observation = None
        if r:
            observation = {k: _dolphin_value(v) for k, v in r.items()}
        orig = dict(device="single hydrophone (icListen)" if dev == "Single_hydrophone"
                    else "Tetra (4-hydrophone compact array)", device_folder=dev, file_name=fname,
                    file_timestamp=stamp, file_timestamp_tz="UTC" if dev == "Single_hydrophone" else "UTC+2",
                    recording_start_utc=t_utc.isoformat() if t_utc is not None else None,
                    observation_match=match, visually_observed=observed,
                    behaviour_percent={DOLPHIN_STATES[k]: v for k, v in pct.items()} if observed else None,
                    dominant_behaviour=DOLPHIN_STATES[max(pct, key=pct.get)] if observed else None,
                    whistle_annotated=stem in contours, n_whistle_contours=len(events), observation=observation)
        if dev == "Tetra" and t_utc is not None and str(t_utc.year) in coords:
            orig["hydrophone_coordinates_m"] = coords[str(t_utc.year)]
        yield dict(zip=(str(zp), n), meta=sample_meta(
            safe_key(f"{'single' if dev == 'Single_hydrophone' else 'tetra'}_{stem}"), "dolphinfree",
            f"{zp.name}:{n}", species=species, behavior_label=DOLPHIN_STATES[state] if state else None,
            behavior_label_kind="behavioural_state" if state else None, behavior_label_raw=state,
            caller_id=None, events=events, original=orig))


# ------------------------------------------------------------------ HumBugDB, UrbanSound8K (no behaviour labels)
NOTES["humbugdb"] = dict(source="HF BEANS humbugdb parquet snapshot", labels="species = mosquito label; "
                         "behavior_label null; split = BEANS split.")
NOTES["urbansound8k"] = dict(source="HF UrbanSound8K parquet snapshot", labels="no animal / behaviour labels; class "
                             "in original.class (dog_bark is the only animal class); split null, fold in original.")


def humbugdb():
    seen = set()
    for fname, r, a in _parquet_rows(sorted((DATASETS / "beans_humbugdb" / "data").glob("*.parquet")),
                                     audio_col="path"):
        name = a["path"]
        if name in seen:
            continue
        seen.add(name)
        yield dict(raw=a["bytes"], meta=sample_meta(
            safe_key(name.rsplit(".", 1)[0]), "humbugdb", f"{fname}:{name}", split=fname.split("-")[0],
            species=r["label"], original=_drop(r, "path")))


def urbansound8k():
    for fname, r, a in _parquet_rows(sorted((DATASETS / "urbansound8K" / "data").glob("*.parquet"))):
        name = r["slice_file_name"]
        yield dict(raw=a["bytes"], meta=sample_meta(
            safe_key(name.rsplit(".", 1)[0]), "urbansound8k", f"{fname}:{name}",
            species="dog" if r["class"] == "dog_bark" else None, original=_drop(r, "audio")))


# ------------------------------------------------------------------ Clotho
CLOTHO_SPLITS = ("development", "validation", "evaluation")
NOTES["clotho"] = dict(
    source="Clotho v2.1 (Drossos et al. 2020), Zenodo record 4783391: development 3,839 / validation 1,045 / "
           "evaluation 1,045 clips of 15-30 s from Freesound",
    labels="no class labels. original.captions = the five captions of the clip (caption_1..5 of "
           "clotho_captions_<split>.csv); the Freesound metadata row (keywords, sound_id, sound_link, "
           "start_end_samples, manufacturer, license) is kept in original. split = the official split.",
    extraction="the .7z archives are extracted once (py7zr) to AUDIO_CACHE/clotho_raw/<split>/; nothing is "
               "extracted inside ~/datasets",
    caveat="ESC-50 clips also come from Freesound: check for overlap before mixing Clotho and ESC-50.")


def clotho_extract(split: str) -> Path:
    """Folder with the extracted wav files of one split (extracts the archive on first use)."""
    from hackatum.paths import AUDIO_CACHE

    out = AUDIO_CACHE / "clotho_raw" / split
    if not (out / ".done").exists():
        import py7zr

        out.mkdir(parents=True, exist_ok=True)
        with py7zr.SevenZipFile(DATASETS / "clotho" / f"clotho_audio_{split}.7z") as z:
            z.extractall(out)
        (out / ".done").write_text("ok\n")
    return out


def clotho():
    from hackatum.datasets import clotho as C

    keys = C.keys()
    for split in CLOTHO_SPLITS:
        caps = C.captions(split)
        meta = C.read_csv(DATASETS / "clotho" / f"clotho_metadata_{split}.csv").set_index("file_name")
        wavs = {p.name: p for p in clotho_extract(split).rglob("*.wav")}
        missing = set(caps.file_name) - set(wavs)
        if missing:
            raise FileNotFoundError(f"clotho {split}: {len(missing)} captioned files without audio")
        for r in caps.itertuples(index=False):
            name = r.file_name
            m = meta.loc[name].to_dict() if name in meta.index else {}
            captions = [str(getattr(r, f"caption_{i}")) for i in range(1, 6)]
            yield dict(file=wavs[name], meta=sample_meta(
                keys[(split, name)], "clotho", f"clotho_audio_{split}.7z:{name}", split=split,
                original=dict(m, file_name=name, captions=captions)))


SOURCES = dict(esc50=esc50, zebra_finch=zebra_finch, watkins=watkins, animal_sounds=animal_sounds,
               inat_mini=inat_mini, catmeows=catmeows, soundwel=soundwel, barkopedia_activity=barkopedia_activity,
               beans_next_t2_behavior=beans_next_t2_behavior, meerkat=meerkat,
               egyptian_fruit_bat=egyptian_fruit_bat, humbugdb=humbugdb, urbansound8k=urbansound8k,
               goat_bleatings=goat_bleatings, dolphinfree=dolphinfree, clotho=clotho, dogspeak=dogspeak, dswp=dswp,
               openwhistle=openwhistle)

