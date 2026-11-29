"""`animal-sounds` collection (HF, loose files + one metadata.csv per part): dogs, giant otter, macaque, orca.

Parts and labels (species / call_type / caller_id):

| part        | species      | call_type                                  | caller_id | clips kept |
|-------------|--------------|--------------------------------------------|-----------|------------|
| dogs        | dog          | bark context: aggression / contact / play  | dog name  | 688 bouts (Yin & McCowan 2004; 5 bouts stored as both .aif and .wav are kept once) |
| giant_otter | giant otter  | 21 call types (Mumm & Knoernschild)        | ""        | 441 (the 441 byte-identical "Audio S..." copies without metadata are ignored) |
| macaque     | macaque      | coo                                        | monkey ID | 150 per individual (seeded sample of 7285 coos, 8 monkeys) |
| orca        | killer whale | call / no_call (Orcasound, presence only)  | ""        | 594 four-second clips |

The NIPS4B `birds` part is not used: labels are collapsed multi-labels with a median of 7 files per class.

- Audio: files are kept whole up to MAX_S = 10 s; longer dog bouts (up to 179 s) are cut to the 10 s window with
  the highest energy (same rule as `watkins`). Stereo dog recordings (camcorder microphone) are averaged to mono.
  Native sample rates are kept (macaque: 24.4 / 44.1 kHz, confounded with the individual; otter 48 / 96 kHz).
- `label` = "<species> | <call_type>" is the class used for the split.
- split (frozen, seed 0), ~80/20 fit/heldout: dogs are DOG-DISJOINT (`common.group_disjoint_split` over the 10
  dogs, approximately stratified by context); the other parts are stratified per clip (macaque by individual,
  otter by call type, orca by label) because they carry no recording/session information.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from hackatum.datasets.common import SEED, group_disjoint_split, grouped_stratified_split, make_dir, to_mono, write_wav
from hackatum.datasets.watkins import MAX_S, loudest_window
from hackatum.paths import AUDIO_CACHE, DATASETS

NAME = "animal_sounds"
SOURCE_DIR = DATASETS / "animal-sounds"
PARTS = ("dogs", "giant_otter", "macaque", "orca")
SPECIES = {"dogs": "dog", "giant_otter": "giant otter", "macaque": "macaque", "orca": "killer whale"}
MACAQUE_PER_INDIVIDUAL = 150


def _rows(part: str, source_dir: Path, seed: int) -> pd.DataFrame:
    """Metadata of one part -> columns file_name, call_type, caller_id (only files that exist)."""
    meta = pd.read_csv(Path(source_dir) / part / "metadata.csv")
    if part == "dogs":
        d = pd.DataFrame(dict(file_name=meta.file_name, call_type=meta.context, caller_id=meta.name))
    elif part == "giant_otter":
        d = pd.DataFrame(dict(file_name=meta.file_name, call_type=meta.label.str.strip().str.lower(), caller_id=""))
    elif part == "macaque":
        d = pd.DataFrame(dict(file_name=meta.file_name, call_type="coo", caller_id=meta.label))
        d = d.sort_values("file_name").sample(frac=1.0, random_state=seed)
        d = d.groupby("caller_id", sort=False).head(MACAQUE_PER_INDIVIDUAL)
    else:
        d = pd.DataFrame(dict(file_name=meta.file_name, call_type=meta.label, caller_id=""))
    d = d[[(Path(source_dir) / part / f).exists() for f in d.file_name]].sort_values("file_name")
    d = d[~d.file_name.map(lambda f: Path(f).stem.strip()).duplicated()]  # dogs: 5 bouts exist as .aif and .wav
    return d.reset_index(drop=True)


def build(source_dir: Path = SOURCE_DIR, audio_dir: Path = AUDIO_CACHE / NAME, overwrite: bool = False,
          parts: tuple[str, ...] = PARTS, seed: int = SEED) -> pd.DataFrame:
    audio_dir = make_dir(audio_dir)
    rows = []
    for part in parts:
        for r in _rows(part, source_dir, seed).itertuples():
            src = Path(source_dir) / part / r.file_name
            info = sf.info(src)
            if info.frames == 0:
                continue
            clip_id = f"{part}_{re.sub(r'[^A-Za-z0-9_.-]', '_', Path(r.file_name).stem.strip())}"
            out = audio_dir / f"{clip_id}.wav"
            sr, src_dur = info.samplerate, info.frames / info.samplerate
            a, b = (0, info.frames) if src_dur <= MAX_S else (None, None)
            if overwrite or not out.exists() or a is None:
                x, sr = sf.read(src, dtype="float32")
                x = to_mono(x)
                a, b = loudest_window(x, sr)
                if overwrite or not out.exists():
                    write_wav(out, x[a:b], sr, subtype="PCM_24" if info.subtype == "PCM_24" else "PCM_16")
            rows.append(dict(
                clip_id=clip_id, dataset=NAME, audio_path=str(out.resolve()), sample_rate=int(sr),
                duration_s=(b - a) / sr, source=f"{part}/{r.file_name}", species=SPECIES[part],
                call_type=str(r.call_type), caller_id=str(r.caller_id), part=part,
                label=f"{SPECIES[part]} | {r.call_type}", source_duration_s=float(src_dur), win_t0=a / sr,
                n_channels_source=info.channels,
            ))
    df = pd.DataFrame(rows)
    if df["clip_id"].duplicated().any():
        raise ValueError(f"duplicate clip ids: {df.clip_id[df.clip_id.duplicated()].tolist()[:5]}")
    df["split"] = ""
    for part, g in df.groupby("part"):
        if part == "dogs":
            s = group_disjoint_split(g["call_type"], g["caller_id"], seed=seed)
        elif part == "macaque":
            s = grouped_stratified_split(g["caller_id"], seed=seed)
        else:
            s = grouped_stratified_split(g["call_type"], seed=seed)
        df.loc[g.index, "split"] = np.asarray(s)
    return df.sort_values("clip_id").reset_index(drop=True)
