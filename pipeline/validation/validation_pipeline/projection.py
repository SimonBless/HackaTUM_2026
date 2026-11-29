"""Read a projection folder written by the alignment stage and apply the map (alignment PRD, sections 5 and 6).

    <root>/<name>/seed_<seed>/transform.npz    weight, mean_a, mean_b, optional proj_a_mean / proj_a_components
    <root>/<name>/seed_<seed>/alignment.json   models, layers, the sources the map was fitted on
    <root>/<name>/seed_<seed>/rows_a.parquet   the audio rows that were in the fit

The formula is this stage's own copy; ``tests/test_validation.py`` compares it with the alignment stage's class::

    project_audio(x) = l2(P(l2(x)) - mean_a) @ weight      P(z) = (z - proj_a_mean) @ proj_a_components.T, if stored
    project_text(y)  = l2(l2(y) - mean_b)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = os.path.expanduser("~/alignments")
NORM_FLOOR = 1e-10


def projections_root() -> Path:
    """``$HK_ALIGNMENTS``, default ``~/alignments``."""
    return Path(os.environ.get("HK_ALIGNMENTS", DEFAULT_ROOT))


def projection_dir(name_or_path) -> Path:
    path = Path(name_or_path)
    return path if path.is_dir() else projections_root() / str(name_or_path)


def _seed_folders(base: Path) -> tuple[list[int], list[int]]:
    """Complete seed folders of a projection: those that belong to it, and those that do not.

    Unfinished ``.partial`` and ``.old`` folders are ignored. When ``projection.json`` records a fingerprint, a seed
    folder belongs to the projection only if its own fingerprint, without ``seed``, is equal to it (alignment PRD
    5.5); a folder left over from an earlier fit under the same name does not.
    """
    belonging, foreign = [], []
    if not base.is_dir():
        return belonging, foreign
    shared = base / "projection.json"
    expected = json.loads(shared.read_text()).get("fingerprint") if shared.is_file() else None
    for child in base.iterdir():
        if not (child.name.startswith("seed_") and child.name[5:].isdigit() and (child / "transform.npz").is_file()
                and (child / "alignment.json").is_file()):
            continue
        belongs = True
        if expected is not None:
            try:
                own = dict(json.loads((child / "alignment.json").read_text()).get("fingerprint") or {})
            except (OSError, json.JSONDecodeError):
                own = None
            belongs = own is not None and {k: v for k, v in own.items() if k != "seed"} == expected
        (belonging if belongs else foreign).append(int(child.name[5:]))
    return sorted(belonging), sorted(foreign)


def finished_seeds(name_or_path) -> list[int]:
    """Seeds with a complete folder that belongs to this projection."""
    return _seed_folders(projection_dir(name_or_path))[0]


def foreign_seeds(name_or_path) -> list[int]:
    """Complete seed folders that were fitted from other inputs than ``projection.json`` describes; never scored."""
    return _seed_folders(projection_dir(name_or_path))[1]


def seed_identity(name_or_path, seed: int) -> dict:
    """What identifies the stored map of one seed: when it was fitted, and the size and time of ``transform.npz``.

    Nothing about what the map was fitted on is taken.
    """
    path = projection_dir(name_or_path) / f"seed_{int(seed)}"
    stat = (path / "transform.npz").stat()
    created = json.loads((path / "alignment.json").read_text()).get("created")
    return {"created": created, "transform_bytes": stat.st_size, "transform_mtime_ns": stat.st_mtime_ns}


def list_projections() -> list[str]:
    root = projections_root()
    return sorted(p.name for p in root.iterdir() if p.is_dir() and finished_seeds(p)) if root.is_dir() else []


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), NORM_FLOOR)


@dataclass(frozen=True)
class ModelPair:
    """What a projection says about its two sides."""

    name: str
    audio_model: str
    audio_layer: int
    text_model: str
    text_layer: int
    fit_windows: tuple[str, ...]  # windows of the audio the map was fitted on, e.g. ("whole",) or ("1s",)
    # (window, length_s, hop_s) where projection.json records the rule; hop_s is the stride
    window_rules: tuple[tuple[str, float | None, float | None], ...] = ()

    def window_rule(self, window: str) -> tuple[float | None, float | None] | None:
        for name, length_s, hop_s in self.window_rules:
            if name == window:
                return length_s, hop_s
        return None


def _pair_from(name: str, info: dict) -> ModelPair:
    a, b = info["a"], info["b"]
    if a.get("modality") != "audio" or b.get("modality") != "text":
        raise ValueError(f"{name}: side A is {a.get('modality')}, side B is {b.get('modality')}; "
                         "this version scores projections from audio (A) into text (B)")
    rules = {}
    for source in a["sources"]:
        window = source.get("window") or {}  # projection.json: a copy of the store's window.json
        rules.setdefault(source["unit"], (window.get("length_s"), window.get("hop_s")))
    return ModelPair(name, a["model"], int(a["layer"]), b["model"], int(b["layer"]), tuple(sorted(rules)),
                     tuple((w, *rules[w]) for w in sorted(rules)))


TEXT_MODEL_FIELDS = ("encoder", "checkpoint", "revision", "pooling", "sink_prefix", "hf_repo",
                     "backend", "pooling_mode", "encoder_spec", "weights_sha256")  # the last four: general text stage


def text_model_spec(name_or_path) -> dict:
    """Which text encoder the projection's text model is: encoder, checkpoint, revision, pooling.

    Read from ``projection.json`` and nothing else. Only the fields that describe the model are taken; no text list
    and no text embedding of the training side is opened, here or anywhere in this stage.
    """
    base = projection_dir(name_or_path)
    shared = base / "projection.json"
    if not shared.is_file():
        raise FileNotFoundError(f"{base}: no projection.json, so the folder does not say which text encoder its "
                                "text model is (alignment PRD 5.5)")
    side = json.loads(shared.read_text())["b"]
    described = (side.get("sources") or [{}])[0].get("embedding") or {}
    spec = {key: described[key] for key in TEXT_MODEL_FIELDS if described.get(key) is not None}
    if "encoder" not in spec:
        raise ValueError(f"{base.name}: projection.json does not name the encoder of text model {side.get('model')!r}")
    return spec


def model_pair(name_or_path) -> ModelPair:
    """Models, layers and the windows the map was fitted on.

    Read from ``<name>/projection.json`` (alignment PRD 5.5: what all seeds share, with the window rule of every
    audio source). Folders written before that file existed are read from the seeds' ``alignment.json``, which
    must agree.
    """
    base = projection_dir(name_or_path)
    seeds = finished_seeds(base)
    if not seeds:
        raise FileNotFoundError(f"no finished seed in {base}")
    shared = base / "projection.json"
    if shared.is_file():
        return _pair_from(base.name, json.loads(shared.read_text()))
    pairs = {_pair_from(base.name, json.loads((base / f"seed_{seed}" / "alignment.json").read_text()))
             for seed in seeds}
    if len(pairs) != 1:
        raise ValueError(f"{base.name}: the seeds do not agree on models, layers or windows: {pairs}")
    return pairs.pop()


@dataclass
class Projection:
    """The map of one seed."""

    weight: np.ndarray  # [d_A', d_B], rows orthonormal
    mean_a: np.ndarray
    mean_b: np.ndarray
    proj_a_mean: np.ndarray | None = None
    proj_a_components: np.ndarray | None = None
    path: Path | None = None

    @classmethod
    def load(cls, name_or_path, seed: int) -> Projection:
        path = projection_dir(name_or_path) / f"seed_{int(seed)}"
        with np.load(path / "transform.npz") as data:
            arrays = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
        return cls(arrays["weight"], arrays["mean_a"].reshape(-1), arrays["mean_b"].reshape(-1),
                   arrays.get("proj_a_mean"), arrays.get("proj_a_components"), path)

    def before_weight(self, x) -> np.ndarray:
        """``[n, d_A']`` with ``project_audio(x) == before_weight(x) @ weight``."""
        z = _l2(np.asarray(x, dtype=np.float32))
        if self.proj_a_mean is not None:
            z = (z - self.proj_a_mean.reshape(-1)) @ self.proj_a_components.T
        return _l2(z - self.mean_a)

    def project_audio(self, x) -> np.ndarray:
        """Raw audio rows ``[n, d_A]`` -> ``[n, d_B]`` in the text space."""
        return self.before_weight(x) @ self.weight

    def project_text(self, y) -> np.ndarray:
        """Raw text rows ``[m, d_B]`` -> the same coordinates, unit length."""
        return _l2(_l2(np.asarray(y, dtype=np.float32)) - self.mean_b)

    def fit_keys(self) -> set[tuple[str, str]]:
        """``(dataset, key)`` of every audio recording that was in the fit."""
        path = self.path / "rows_a.parquet" if self.path is not None else None
        if path is None or not path.is_file():
            return set()
        rows = pd.read_parquet(path, columns=["dataset", "key"])
        return set(zip(rows["dataset"], rows["key"].astype(str)))
