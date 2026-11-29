"""Build a concatenated audio "encoder" from cached ones (encoder ensemble, label-free).

Each source is taken at its chosen layer, L2-normalised, optionally PCA-reduced (fitted on all clips of the
dataset, no labels), scaled by 1/sqrt(#sources) and concatenated. Rows are joined on clip id.

    python -I scripts/make_concat_encoder.py --dataset zebra_finch --name cat_a2v_aves \
        --sources animal2vec:last aves_bio:last --pca 256
"""

import argparse

import numpy as np

from hackatum import cache


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)  # same floor as the old align.l2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--sources", nargs="+", required=True, help="encoder:layer (layer int or 'last')")
    ap.add_argument("--pca", type=int, default=0, help="reduce each source to this many dims (0 = keep)")
    a = ap.parse_args()

    parts, ids_ref, info = [], None, {"sources": a.sources, "pca": a.pca}
    for s in a.sources:
        enc, layer = s.split(":")
        x, ids, _ = cache.load_audio(a.dataset, enc, "resample", layer if layer == "last" else int(layer))
        order = {c: i for i, c in enumerate(ids)}
        if ids_ref is None:
            ids_ref = [c for c in ids]
        else:
            ids_ref = [c for c in ids_ref if c in order]
        parts.append((x.astype(np.float32), order))
    mats = []
    for x, order in parts:
        m = l2(x[[order[c] for c in ids_ref]])
        if a.pca and a.pca < m.shape[1]:
            mc = m - m.mean(0)
            _, _, vt = np.linalg.svd(mc, full_matrices=False)
            m = l2(mc @ vt[: a.pca].T)
        mats.append(m / np.sqrt(len(parts)))
    z = np.concatenate(mats, 1).astype(np.float16)
    cache.save_audio(a.dataset, a.name, "resample", {0: z}, ids_ref, info)
    print(a.dataset, a.name, z.shape)


if __name__ == "__main__":
    main()
