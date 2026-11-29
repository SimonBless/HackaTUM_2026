"""Dataset manifests: one parquet file per dataset, one row per clip.

Required columns (extra columns are allowed and kept):

| column      | type  | meaning                                                                    |
|-------------|-------|----------------------------------------------------------------------------|
| clip_id     | str   | unique within the dataset, stable across runs, filesystem-safe             |
| dataset     | str   | dataset key, e.g. "esc50", "zebra_finch", "meerkat"                        |
| audio_path  | str   | absolute path to a mono WAV in AUDIO_CACHE (already clipped)               |
| sample_rate | int   | sample rate of audio_path                                                  |
| duration_s  | float | clip duration in seconds                                                   |
| source      | str   | where the clip came from (original file / zip member / parquet row)        |
| species     | str   | label at species level, "" if unknown                                      |
| call_type   | str   | label at call-type level, "" if unknown                                    |
| caller_id   | str   | label at caller level, "" if unknown                                       |
| split       | str   | "fit" (alignment may see the audio, never the labels), "heldout"           |
|             |       | (final frozen evaluation only) or "unlabelled" (demo target)               |

Labels are only ever used for scoring. Alignment code must not read the label columns.
"""

import pandas as pd

from hackatum.paths import MANIFESTS

COLUMNS = {
    "clip_id": str,
    "dataset": str,
    "audio_path": str,
    "sample_rate": int,
    "duration_s": float,
    "source": str,
    "species": str,
    "call_type": str,
    "caller_id": str,
    "split": str,
}
LABEL_LEVELS = ("species", "call_type", "caller_id")
SPLITS = ("fit", "heldout", "unlabelled")


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest is missing columns: {missing}")
    if df["clip_id"].duplicated().any():
        raise ValueError("clip_id must be unique")
    bad = set(df["split"]) - set(SPLITS)
    if bad:
        raise ValueError(f"unknown split values: {bad}")
    df = df.copy()
    for col in LABEL_LEVELS:
        df[col] = df[col].fillna("")
    return df.astype(COLUMNS)


def save(df: pd.DataFrame, dataset: str) -> None:
    df = validate(df)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(MANIFESTS / f"{dataset}.parquet", index=False)


def load(dataset: str) -> pd.DataFrame:
    return validate(pd.read_parquet(MANIFESTS / f"{dataset}.parquet"))
