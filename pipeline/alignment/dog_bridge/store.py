"""Read the shared stores (AGENTS.md D4): audio embeddings and word vocabularies. Nothing is written here."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(os.environ.get("HK_WORK", os.path.expanduser("~/embeddings")))


def audio(dataset: str, window: str, model: str, layer: int) -> np.ndarray:
    """float32 [n_windows, d]: one layer of one model, rows aligned with windows(dataset, window)."""
    d = WORK / "audio" / dataset / window / model
    if not (d / "meta.json").exists():
        raise FileNotFoundError(f"{d} is not finished (no meta.json)")
    return np.load(d / f"layer_{layer:02d}.npy").astype(np.float32)


def audio_meta(dataset: str, window: str, model: str) -> dict:
    return json.loads((WORK / "audio" / dataset / window / model / "meta.json").read_text())


def windows(dataset: str, window: str) -> pd.DataFrame:
    return pd.read_parquet(WORK / "audio" / dataset / window / "windows.parquet")


def vocab(name: str, prompt: str, encoder: str) -> tuple[np.ndarray, pd.DataFrame]:
    """float32 [n_words, d] (L2-normalised by embed_vocab.py) and the word table, rows aligned."""
    d = WORK / "vocab" / name
    return np.load(d / prompt / f"{encoder}.npy").astype(np.float32), pd.read_parquet(d / "words.parquet")


CANDIDATE_SETS = {  # name -> filter_words arguments; `relevant` additionally keeps the words closest to the audio
    "wn": dict(min_semcor=1, max_tokens=2),          # every lemma seen in SemCor (about 21k)
    "wn_freq": dict(min_semcor=5, max_tokens=1),     # frequent single words (about 6k)
    "wn_rel": dict(min_semcor=1, max_tokens=2),      # of `wn`, the 2000 words closest to the mean audio embedding
}
RELEVANT_TOP = 2000


def filter_words(words: pd.DataFrame, min_semcor: int = 1, max_tokens: int = 2) -> np.ndarray:
    """Rows of a vocabulary worth offering to the selection. WordNet: lower-case lemmas of at most `max_tokens`
    words that occur at least `min_semcor` times in SemCor (drops proper names, taxonomy and rare lemmas whose
    text embedding is mostly tokeniser noise). Vocabularies without `semcor_count` are kept whole."""
    if "semcor_count" not in words:
        return np.arange(len(words))
    ok = words.word.str.fullmatch(r"[a-z][a-z'-]*( [a-z][a-z'-]*){0,%d}" % (max_tokens - 1)) & (
        words.semcor_count >= min_semcor) & (words.word.str.len() >= 3)
    return np.flatnonzero(ok.to_numpy())
