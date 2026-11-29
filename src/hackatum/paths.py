"""Shared storage locations. Override any of them with the matching environment variable.

Large files never go into the repo: datasets, weights, extracted audio, embeddings and caches live on the
shared NAS under ~ (the shared group). Results that are small (JSON/CSV) go into `results/`
inside the repo.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATASETS = Path(os.environ.get("HK_DATASETS", os.path.expanduser("~/datasets")))  # read-only, never extract here
MODELS = Path(os.environ.get("HK_MODELS", os.path.expanduser("~/models")))
WORK = Path(os.environ.get("HK_WORK", os.path.expanduser("~/embeddings")))

MANIFESTS = WORK / "manifests"  # <dataset>.parquet
AUDIO_CACHE = WORK / "audio_cache"  # <dataset>/<clip_id>.wav, extracted/clipped audio
EMBEDDINGS = WORK / "emb"  # see hackatum.cache
TEXT_LAYERS = WORK / "text"  # per-layer text embeddings of the bag of words, see hackatum.cache
RESULTS = Path(os.environ.get("HK_RESULTS", REPO_ROOT / "results"))
