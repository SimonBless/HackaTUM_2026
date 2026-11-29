"""Embedding cache shared by audio and text encoders.

Layout under EMBEDDINGS:

    audio/<dataset>/<encoder>/<variant>/layer_<k>.npy   float16 [n_clips, d], pooled, rows in `ids` order
    audio/<dataset>/<encoder>/<variant>/ids.txt         one clip_id per line
    audio/<dataset>/<encoder>/<variant>/info.json       checkpoint, revision/hash, pooling, sample rate, ...
    text/<dataset>/<encoder>/<text_set>/emb.npy         float16 [n_texts, d]
    text/<dataset>/<encoder>/<text_set>/texts.parquet   columns: text_id, text, label_level, label, template

`variant` names the preprocessing, e.g. "resample" or "timeexp8". Layer index `k` counts transformer blocks
from 1; layer 0 is the pre-transformer embedding if an encoder exposes it. `last` is stored as its real index
and recorded in info.json["last_layer"].

Text labels (label_level, label) are evaluation metadata like the audio labels: alignment code must not use them.

Per-layer text embeddings of the bag of words (configs/bag_of_words/) live under TEXT_LAYERS (~/embeddings/text),
with the same structure as ~/embeddings/audio/<dataset>/<window>/<model>/:

    text/catalog.parquet                               one row per (dataset, list, model); rebuilt from meta.json
    text/<dataset>/<list>/texts.parquet                columns: row, animal, text (order of the YAML list(s))
    text/<dataset>/<list>/list.json                    source YAML(s) with sha256, git commit, n_texts
    text/<dataset>/<list>/<model>/layer_XX.npy         float16 [n_texts, d], not normalised; layer_00 = token
                                                       embeddings, layer_k = output of block k
    text/<dataset>/<list>/<model>/meta.json            checkpoint, pooling, layers, dims, checks, created

`<dataset>` uses the audio dataset names, and each dataset has its own folder configs/bag_of_words/<dataset>/.
`<list>` (labels, words_20, words_30, words_40, words_50, words_100) takes the
place of the audio `<window>`; `<model>` names the encoder and its pooling (e.g. qwen3_8b_mean).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hackatum.paths import EMBEDDINGS, TEXT_LAYERS


def audio_dir(dataset: str, encoder: str, variant: str = "resample") -> Path:
    return EMBEDDINGS / "audio" / dataset / encoder / variant


def text_dir(dataset: str, encoder: str, text_set: str) -> Path:
    return EMBEDDINGS / "text" / dataset / encoder / text_set


def save_audio(dataset, encoder, variant, layers: dict[int, np.ndarray], ids: list[str], info: dict) -> Path:
    d = audio_dir(dataset, encoder, variant)
    d.mkdir(parents=True, exist_ok=True)
    for k, x in layers.items():
        if x.shape[0] != len(ids):
            raise ValueError(f"layer {k}: {x.shape[0]} rows but {len(ids)} ids")
        np.save(d / f"layer_{k}.npy", x.astype(np.float16))
    (d / "ids.txt").write_text("\n".join(ids) + "\n")
    info = {**info, "layers": sorted(layers), "last_layer": info.get("last_layer", max(layers))}
    (d / "info.json").write_text(json.dumps(info, indent=2))
    return d


def load_audio(dataset, encoder, variant="resample", layer: int | str = "last") -> tuple[np.ndarray, list[str], dict]:
    d = audio_dir(dataset, encoder, variant)
    info = json.loads((d / "info.json").read_text())
    k = info["last_layer"] if layer == "last" else int(layer)
    x = np.load(d / f"layer_{k}.npy").astype(np.float32)
    ids = (d / "ids.txt").read_text().split()
    return x, ids, info


def save_text(dataset, encoder, text_set, emb: np.ndarray, texts: pd.DataFrame, info: dict) -> Path:
    if emb.shape[0] != len(texts):
        raise ValueError(f"{emb.shape[0]} embeddings but {len(texts)} texts")
    d = text_dir(dataset, encoder, text_set)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "emb.npy", emb.astype(np.float16))
    texts.to_parquet(d / "texts.parquet", index=False)
    (d / "info.json").write_text(json.dumps(info, indent=2))
    return d


def load_text(dataset, encoder, text_set) -> tuple[np.ndarray, pd.DataFrame, dict]:
    d = text_dir(dataset, encoder, text_set)
    return (
        np.load(d / "emb.npy").astype(np.float32),
        pd.read_parquet(d / "texts.parquet"),
        json.loads((d / "info.json").read_text()),
    )


def text_list_dir(dataset: str, list_name: str) -> Path:
    return TEXT_LAYERS / dataset / list_name


def text_layer_dir(dataset: str, list_name: str, model: str) -> Path:
    return TEXT_LAYERS / dataset / list_name / model


def load_text_layer(dataset: str, list_name: str, model: str, layer: int | str = "last"):
    """Return (float32 [n_texts, d], texts DataFrame, meta dict) for one stored layer."""
    d = text_layer_dir(dataset, list_name, model)
    meta = json.loads((d / "meta.json").read_text())
    k = meta["last_layer"] if layer == "last" else int(layer)
    x = np.load(d / f"layer_{k:02d}.npy").astype(np.float32)
    return x, pd.read_parquet(text_list_dir(dataset, list_name) / "texts.parquet"), meta
