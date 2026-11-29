"""Window-level animal-sound score from clap2_large embeddings -> annotation `animal_clap2l` (see audio_pipeline/animal.py).

    PY=$HK_ENV_ROOT/hk-text/bin/python     # needs open_clip for the text tower (only when the text cache is cold)
    PYTHONPATH=src:pipeline/audio $PY -s -P pipeline/audio/scripts/annotate_animal.py               # every ready window
    PYTHONPATH=src:pipeline/audio $PY -s -P pipeline/audio/scripts/annotate_animal.py esc50 --windows whole 1s
    ... --dry-run | --overwrite

For each (dataset, window) where clap2_large is finished (meta.json) and the annotation is missing (or --overwrite),
writes STORE/<dataset>/<window>/annotations/animal_clap2l.parquet (row, animal_sim, noise_sim, p_animal,
p_animal_std, top_caption) and animal_clap2l.json (captions + hash, text tower, logit scale). CPU only: the text
tower runs once per call (cached under STORE/_text_cache/), then it is one matrix product per window.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pipeline/audio (audio_pipeline)

import argparse  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

from audio_pipeline import animal  # noqa: E402
from audio_pipeline import emb_store as es  # noqa: E402


def todo(datasets, windows, overwrite):
    if not datasets:
        datasets = sorted(p.name for p in es.STORE.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))
    out = []
    for ds in datasets:
        if not (es.STORE / ds).is_dir():
            continue
        ws = windows or sorted(p.name for p in (es.STORE / ds).iterdir() if p.is_dir())
        out += [(ds, w) for w in ws if animal.ready(ds, w) and (overwrite or not animal.is_done(ds, w))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", help="default: every dataset in the store")
    ap.add_argument("--windows", nargs="*", help="default: every window folder of the dataset")
    ap.add_argument("--captions", default=str(animal.CAPTIONS))
    ap.add_argument("--device", default="cpu", help="for the text tower (cpu is fine: ~30 captions)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    os.umask(0o002)
    jobs = todo(a.datasets, a.windows, a.overwrite)
    print(f"{len(jobs)} (dataset, window) to annotate: {' '.join(f'{d}/{w}' for d, w in jobs)}", flush=True)
    if a.dry_run or not jobs:
        return
    caps = animal.load_captions(Path(a.captions))
    text, scale, info = animal.text_embeddings(caps, device=a.device)
    print(f"captions v{caps['version']} {caps['hash']}: {len(caps['animal'])} animal, {len(caps['non_animal'])} "
          f"non-animal; logit scale {scale:.2f}", flush=True)
    for ds, w in jobs:
        t = time.time()
        p = animal.annotate(ds, w, caps, text, scale, info, overwrite=a.overwrite)
        print(f"{ds}/{w}: {p} ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
