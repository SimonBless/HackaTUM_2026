"""Text-only sanity check: leave-one-out nearest-neighbour class accuracy among the texts of a cached text set.

    python -I scripts/text_separability.py [--dataset all] [--encoder all] [--text-set all] [--out results/text_separability.csv]

For every cached dataset x text encoder x text set: each text is assigned the class of its most similar OTHER
text (cosine); the share of correct assignments is the accuracy (chance = largest class share at best ~1/K).
Uses labels, so this is a diagnostic of the text side only, not an alignment result.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from hackatum import cache, text_sets
from hackatum.encoders import text as text_encoders

DATASETS = ("esc50", "zebra_finch", "meerkat", "watkins", "animal_sounds", "animal_mix")


def loo_nn_accuracy(emb: np.ndarray, labels) -> float:
    x = np.asarray(emb, np.float32)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    labels = np.asarray(labels)
    return float((labels[sim.argmax(1)] == labels).mean())


def _split(value, all_values):
    return list(all_values) if value == "all" else [v.strip() for v in value.split(",") if v.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--encoder", default="all")
    ap.add_argument("--text-set", default="all")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rows = []
    for ds in _split(a.dataset, DATASETS):
        for enc in _split(a.encoder, text_encoders.REGISTRY):
            for ts in _split(a.text_set, text_sets.TEXT_SETS):
                if not (cache.text_dir(ds, enc, ts) / "emb.npy").exists():
                    continue
                emb, texts, _ = cache.load_text(ds, enc, ts)
                rows.append({"dataset": ds, "encoder": enc, "text_set": ts, "n_texts": len(texts),
                             "n_classes": texts["label"].nunique(),
                             "loo_nn_acc": round(loo_nn_accuracy(emb, texts["label"]), 4)})
    df = pd.DataFrame(rows)
    if a.out:
        df.to_csv(a.out, index=False)
    if len(df):
        print(df.pivot_table(index=["dataset", "encoder"], columns="text_set", values="loo_nn_acc", sort=False)
              .reindex(columns=[t for t in text_sets.TEXT_SETS if t in set(df["text_set"])]).round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
