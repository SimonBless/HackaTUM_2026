"""Build class-subset copies of a dataset (for the identifiability-vs-number-of-classes curve).

For each N and draw r, writes dataset ``<src>_c<N>_r<r>``: a manifest with only the clips of N randomly drawn
classes (same split), text caches filtered to those classes, and symlinks to the source audio caches
(``cache.load_audio`` joins on the manifest's clip ids, so extra rows are ignored).

    python -I scripts/make_class_subsets.py --dataset animal_mix --level species --n 5 10 20 40 --draws 3
"""

import argparse
import os

import numpy as np

from hackatum import cache, manifest
from hackatum.paths import EMBEDDINGS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--level", default="species")
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--draws", type=int, default=3)
    a = ap.parse_args()

    man = manifest.load(a.dataset)
    lab = man[a.level].astype(str)
    classes = sorted(c for c in lab.unique() if c)
    text_root = EMBEDDINGS / "text" / a.dataset
    audio_root = EMBEDDINGS / "audio" / a.dataset
    for n in a.n:
        for r in range(a.draws):
            rng = np.random.default_rng(1000 * n + r)
            keep = set(rng.choice(classes, size=min(n, len(classes)), replace=False).tolist())
            name = f"{a.dataset}_c{n}_r{r}"
            manifest.save(man[lab.isin(keep)].reset_index(drop=True), name)
            dst_audio = EMBEDDINGS / "audio" / name
            dst_audio.mkdir(parents=True, exist_ok=True)
            for enc in audio_root.iterdir():
                link = dst_audio / enc.name
                if not link.exists():
                    os.symlink(enc, link)
            for enc in text_root.iterdir():
                for ts in enc.iterdir():
                    try:
                        emb, texts, info = cache.load_text(a.dataset, enc.name, ts.name)
                    except Exception:
                        continue
                    m = (texts["label_level"].astype(str) != a.level) | texts["label"].astype(str).isin(keep)
                    m = m.to_numpy()
                    cache.save_text(name, enc.name, ts.name, emb[m], texts[m].reset_index(drop=True),
                                    {**info, "subset_of": a.dataset, "classes": sorted(keep)})
            print(name, len(keep), int(lab.isin(keep).sum()), "clips")


if __name__ == "__main__":
    main()
