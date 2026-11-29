"""Word vocabularies and their per-word text embeddings (one matrix per text encoder).

Layout under VOCAB (= HK_WORK/vocab):

    vocab/<vocab>/words.parquet              one row per word, row order = embedding row order (see below)
    vocab/<vocab>/vocab.json                 source, filters, n_words, sha256 of the word list, created
    vocab/<vocab>/<prompt>/<encoder>.npy     float32 [n_words, d], L2-normalised, rows aligned with words.parquet
    vocab/<vocab>/<prompt>/<encoder>.json    encoder info (checkpoint, pooling, dim, template, git commit, ...)

`<prompt>` names how a word was turned into text: `word` = the bare word, `photo` = "a photo of a {word}.",
`sound` = "the sound of {word}.", `dog` = "a dog barking, {word}.".

Vocabularies:
    imagenet1k       998 ImageNet-1k class names (CLIP's cleaned list); columns row, word, source_ids.
                     Prompts word, photo.
    wordfreq_en50k   the 50,000 most frequent English words (wordfreq 3.1.1, `large` list, lowercase a-z only),
                     sorted by frequency; columns row, word, rank (1 = most frequent), zipf (log10 per billion
                     words + 9). Prompt word. Ties in frequency keep wordfreq's order (alphabetical within a bin).

Frequency-sorted vocabularies are cut by row: `top=10_000` keeps the 10k most frequent words, in both `words()`
and `load()`, so the same prefix lines up across encoders. Cut by frequency instead with `min_zipf=`.

    from hackatum import vocab
    words = vocab.words("wordfreq_en50k", top=20_000)                       # DataFrame
    X, meta = vocab.load("wordfreq_en50k", "larger_clap_general", top=20_000)  # [20000, d] + meta dict
    allx = vocab.load_all("wordfreq_en50k", top=10_000)                     # {encoder: array}
    vocab.encoders("wordfreq_en50k")                                        # encoders available
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hackatum.paths import WORK

VOCAB = WORK / "vocab"
PROMPTS = {"word": "{}", "photo": "a photo of a {}.",
           # audio-caption style prompts for the CLAP text towers (dog-bridge experiment)
           "sound": "the sound of {}.", "dog": "a dog barking, {}."}


def vocab_dir(name: str) -> Path:
    return VOCAB / name


def _n_rows(name: str, top: int | None, min_zipf: float | None) -> int | None:
    """Number of leading rows to keep for a `top` / `min_zipf` cut (None = all rows)."""
    if min_zipf is None:
        return top
    z = pd.read_parquet(vocab_dir(name) / "words.parquet", columns=["zipf"])["zipf"].to_numpy()
    n = int((z >= min_zipf).sum())  # rows are sorted by frequency, so the kept rows are a prefix
    return n if top is None else min(n, top)


def words(name: str, top: int | None = None, min_zipf: float | None = None) -> pd.DataFrame:
    df = pd.read_parquet(vocab_dir(name) / "words.parquet")
    n = _n_rows(name, top, min_zipf)
    return df if n is None else df.iloc[:n].reset_index(drop=True)


def encoders(name: str, prompt: str = "word") -> list[str]:
    return sorted(p.stem for p in (vocab_dir(name) / prompt).glob("*.npy"))


def load(name: str, encoder: str, prompt: str = "word", top: int | None = None, min_zipf: float | None = None,
         mmap: bool = True) -> tuple[np.ndarray, dict]:
    """Embeddings [n, d] (rows = `words(name, top, min_zipf)`) and the encoder's meta dict."""
    d = vocab_dir(name) / prompt
    x = np.load(d / f"{encoder}.npy", mmap_mode="r" if mmap else None)
    n = _n_rows(name, top, min_zipf)
    return (x if n is None else x[:n]), json.loads((d / f"{encoder}.json").read_text())


def load_all(name: str, prompt: str = "word", top: int | None = None,
             min_zipf: float | None = None) -> dict[str, np.ndarray]:
    return {e: np.asarray(load(name, e, prompt, top, min_zipf)[0]) for e in encoders(name, prompt)}
