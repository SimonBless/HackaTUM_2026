"""Zebra finch vocalisation library (Elie & Theunissen), AdultVocalizations.zip + ChickVocalizations.zip.

One file = one call (or one call sequence); files are kept whole (0.03-15.7 s), no cropping.

- call_type = raw 2-letter call-type prefix of the file name's vocalisation-type field (Ag, Be, DC, Di, LT, Ne,
  So, Te, Th, Tu, Wh); the only remapping is "WC" -> "Wh" (WC is a Whine spelling). The full raw field is kept
  in `vt_raw` (e.g. "NestCSeq", "ThuckC").
- caller_id = bird ID with the case variant HPiHPi4748 merged into HpiHpi4748; "" for Unknown* birds (the raw ID
  is kept in `bird_raw`).
- species = "zebra finch".
- Audio: most files are stereo with two *different* microphones (corr ~0.4), so we keep channel 0 (the louder
  one) instead of averaging. Native 44.1 kHz.
- Exact duplicate audio (48 pairs, see analysis summary): the chick zip is read first and later copies are
  dropped; the one cross-label duplicate pair (HPiHPi4748 NestC-36 == WhineC-08) is dropped entirely.
- split (frozen, seed 0): fit/heldout ~80/20 and BIRD-DISJOINT - every bird is entirely in fit or heldout, so no
  caller_id appears in both. Birds carry several call types, so stratification is approximate:
  `common.group_disjoint_split` searches seeded random bird assignments (200 trials, greedy add/remove) for the one
  whose per-call-type held-out share is closest to 20%. The Unknown* recordings are one group per normalised raw
  ID (Unknown000, Unknown00F, Unknown01F) and are split like birds.
"""

import hashlib
import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import soundfile as sf

from hackatum.datasets.common import group_disjoint_split, make_dir, to_mono, write_wav
from hackatum.paths import AUDIO_CACHE, DATASETS

NAME = "zebra_finch"
SOURCE_DIR = DATASETS / "zebra_finch" / "raw"
ZIPS = (("chick", "ChickVocalizations.zip"), ("adult", "AdultVocalizations.zip"))  # chick first: see docstring
CODE_FIX = {"WC": "Wh"}
BIRD_FIX = {"HPiHPi4748": "HpiHpi4748", "Unknown": "Unknown000"}  # Unknown_ files duplicate Unknown000_
CODES = {"Ag", "Be", "DC", "Di", "LT", "Ne", "So", "Te", "Th", "Tu", "Wh"}


def parse_name(base: str) -> dict | None:
    """'<bird>_<date>-<VT>-<rendition>.wav' (with known deviations) -> fields, or None if it doesn't parse."""
    stem = base.rsplit("/", 1)[-1]
    if not stem.lower().endswith(".wav") or "_" not in stem:
        return None
    stem = stem[:-4]
    bird, rest = stem.split("_", 1)
    m = re.match(r"(\d+)[-_](.*)$", rest)
    if not m:
        return None
    date, rest = m[1], m[2]
    parts = rest.split("-")
    if len(parts) == 1:
        mm = re.match(r"([A-Za-z]+)(.*)", parts[0])
        if not mm:
            return None
        vt, rend = mm[1], mm[2]
    else:
        vt, rend = "".join(parts[:-1]), parts[-1]
    code = CODE_FIX.get(vt[:2], vt[:2])
    if code not in CODES:
        return None
    rend_num = re.match(r"\d*", rend)[0]
    return dict(bird_raw=bird, date=date, vt_raw=vt, rendition=rend, rend_num=rend_num, call_type=code)


def build(source_dir: Path = SOURCE_DIR, audio_dir: Path = AUDIO_CACHE / NAME, overwrite: bool = False):
    """Returns (manifest DataFrame, report dict with unparsed names and dropped duplicates)."""
    audio_dir = make_dir(audio_dir)
    rows, unparsed, dropped = [], [], []
    seen: dict[str, int] = {}
    for age, zname in ZIPS:
        zpath = Path(source_dir) / zname
        with zipfile.ZipFile(zpath) as z:
            for info in sorted(z.infolist(), key=lambda i: i.filename):
                if info.is_dir():
                    continue
                p = parse_name(info.filename)
                if p is None:
                    unparsed.append(f"{zname}:{info.filename}")
                    continue
                raw = z.read(info.filename)
                x, sr = sf.read(io.BytesIO(raw), dtype="float32")
                n_ch = 1 if x.ndim == 1 else x.shape[1]
                mono = to_mono(x, channel=0)
                md5 = hashlib.md5(x.tobytes()).hexdigest()
                if md5 in seen:
                    first = rows[seen[md5]]
                    dropped.append(f"{zname}:{info.filename} == {first['source']}")
                    if first["call_type"] != p["call_type"]:
                        first["_drop"] = True
                        dropped.append(f"(also dropped {first['source']}: conflicting labels)")
                    continue
                stem = Path(info.filename).stem
                clip_id = f"{age}_{re.sub(r'[^A-Za-z0-9_.-]', '_', stem)}"
                out = audio_dir / f"{clip_id}.wav"
                if overwrite or not out.exists():
                    write_wav(out, mono, sr)
                bird = BIRD_FIX.get(p["bird_raw"], p["bird_raw"])
                seen[md5] = len(rows)
                rows.append(
                    dict(
                        clip_id=clip_id,
                        dataset=NAME,
                        audio_path=str(out.resolve()),
                        sample_rate=int(sr),
                        duration_s=len(mono) / sr,
                        source=f"{zname}:{info.filename}",
                        species="zebra finch",
                        call_type=p["call_type"],
                        caller_id="" if bird.startswith("Unknown") else bird,
                        bird_raw=p["bird_raw"],
                        age=age,
                        date=p["date"],
                        vt_raw=p["vt_raw"],
                        rendition=p["rendition"],
                        is_seq="seq" in p["vt_raw"].lower(),
                        mixed_label=p["vt_raw"] == "WhiCNestC",
                        n_channels_source=n_ch,
                        _group=bird,
                        _drop=False,
                    )
                )
    df = pd.DataFrame(rows)
    df = df[~df["_drop"]].reset_index(drop=True)
    df["split"] = group_disjoint_split(df["call_type"], df["_group"]).to_numpy()
    df = df.drop(columns=["_drop", "_group"]).sort_values("clip_id").reset_index(drop=True)
    return df, dict(unparsed=unparsed, dropped_duplicates=dropped)
