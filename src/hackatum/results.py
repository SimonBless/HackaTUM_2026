"""Experiment results: one JSON file per run in RESULTS (small, committed to the repo).

    {
      "run_id": "2026-11-28T14-03_esc50_beats_qwen3emb_geowarp_s0",
      "dataset": "esc50", "audio_encoder": "beats", "audio_variant": "resample", "layer": 12,
      "text_encoder": "qwen3-emb-0.6b", "text_set": "templates_v1",
      "method": "geowarp", "seed": 0, "params": {...},
      "metrics": {"species": {"acc": 0.31, "chance": 0.02, "p_value": 0.01, "n_null": 50}, ...},
      "baselines": {"shuffled_text": {...}, "random_rotation": {...}},
      "per_clip": "per_clip/<run_id>.parquet"   # optional: clip_id, top-k text_ids and scores, for the viewer
    }
"""

import json
from datetime import datetime

from hackatum.paths import RESULTS


def new_run_id(*parts: str) -> str:
    return "_".join([datetime.now().strftime("%Y-%m-%dT%H-%M"), *parts])


def save(result: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{result['run_id']}.json").write_text(json.dumps(result, indent=2))


def load_all() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json"))]
