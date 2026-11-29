"""Clotho v2.1 (audio captioning; Zenodo record 4783391, raw files in ~/datasets/clotho).

One clip = one wav of an official split (development 3,839 / validation 1,045 / evaluation 1,045) with five captions.
`keys()` gives the webdataset key of every clip; the webdataset converter (pipeline/audio/audio_pipeline/
wds_sources.py) and the caption source of the text pipeline (embed_text_layers.py) both use it, so the audio and
text rows match. A key is `<split>-<file stem>` with every character other than letters, digits, '-' and '_'
replaced by '_' (webdataset keys must not contain '.', '/' or spaces). Some file names collide after this
replacement (14 clips in v2.1); the later file (in CSV order) gets the suffix `__2`.
"""

from __future__ import annotations

import pandas as pd

from hackatum.paths import DATASETS

SPLITS = ("development", "validation", "evaluation")
RAW = DATASETS / "clotho"


def safe_key(s: str) -> str:
    """Same rule as pipeline/audio/audio_pipeline/wds.py:safe_key."""
    out = "".join(c if c.isalnum() or c in "-_" else "_" for c in s)
    return out.strip("_") or "x"


def read_csv(path) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(path)


def captions(split: str) -> pd.DataFrame:
    return read_csv(RAW / f"clotho_captions_{split}.csv")


def keys() -> dict[tuple[str, str], str]:
    """(split, file_name) -> unique webdataset key."""
    out, used = {}, set()
    for split in SPLITS:
        for name in captions(split)["file_name"]:
            base = safe_key(f"{split}-{name[:-4]}")
            key, n = base, 1
            while key in used:
                n += 1
                key = f"{base}__{n}"
            used.add(key)
            out[(split, name)] = key
    return out
