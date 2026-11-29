"""Apply a stored alignment (PRD section 6). NumPy only: no torch, no solver library.

    from alignment_pipeline.transform import Alignment

    al = Alignment.load("<name>", seed=...)      # or Alignment.load("/path/to/<name>/seed_<seed>")
    za = al.transform_a(X_raw)                   # A -> B's coordinates, [n, d_B], unit length
    zb = al.transform_b(Y_raw)                   # B in the same coordinates, [m, d_B], unit length
    scores = za @ zb.T                           # cosine similarity

Both functions take raw store rows (any float dtype) and do the same preprocessing as the fit::

    transform_a(x) = l2(P(l2(x)) - mean_a) @ weight      P(z) = (z - proj_a_mean) @ proj_a_components.T, if stored
    transform_b(y) = l2(l2(y) - mean_b)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_ALIGNMENTS_ROOT = os.path.expanduser("~/alignments")
TRANSFORM_FILE = "transform.npz"
INFO_FILE = "alignment.json"
NORM_FLOOR = 1e-10  # as unpaired_rosetta.linalg
PARTIAL_MARK = ".partial"


def alignments_root() -> Path:
    """Root of the stored alignments: ``$HK_ALIGNMENTS``, default ``~/alignments``."""
    return Path(os.environ.get("HK_ALIGNMENTS", DEFAULT_ALIGNMENTS_ROOT))


def seed_dir_name(seed: int) -> str:
    return f"seed_{int(seed)}"


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), NORM_FLOOR)


def alignment_dir(name_or_path, root: Path | None = None) -> Path:
    """The folder of one alignment: ``name_or_path`` itself if it is a folder, else ``<root>/<name>``."""
    path = Path(name_or_path)
    return path if path.is_dir() else (alignments_root() if root is None else Path(root)) / str(name_or_path)


def finished_seeds(name_or_path, root: Path | None = None) -> list[int]:
    """Seeds with a finished folder (``seed_<n>`` holding transform.npz); unfinished ``.partial`` folders are ignored.

    Takes an alignment name (looked up under ``root``, default ``alignments_root()``) or the alignment's folder.
    """
    seeds = []
    base = alignment_dir(name_or_path, root)
    if base.is_dir():
        for child in base.iterdir():
            name = child.name
            if PARTIAL_MARK in name or not name.startswith("seed_") or not name[5:].isdigit():
                continue
            if (child / TRANSFORM_FILE).is_file():
                seeds.append(int(name[5:]))
    return sorted(seeds)


@dataclass
class Alignment:
    """A fitted map from A into B's centred, normalised coordinates."""

    weight: np.ndarray  # [d_A', d_B], rows orthonormal
    mean_a: np.ndarray  # [d_A']
    mean_b: np.ndarray  # [d_B]
    proj_a_mean: np.ndarray | None = None  # [d_A]
    proj_a_components: np.ndarray | None = None  # [d_A', d_A]
    info: dict = field(default_factory=dict)  # alignment.json, when loaded from disk
    path: Path | None = None

    def __post_init__(self) -> None:
        self.weight = np.asarray(self.weight, dtype=np.float32)
        self.mean_a = np.asarray(self.mean_a, dtype=np.float32).reshape(-1)
        self.mean_b = np.asarray(self.mean_b, dtype=np.float32).reshape(-1)
        if (self.proj_a_mean is None) != (self.proj_a_components is None):
            raise ValueError("proj_a_mean and proj_a_components must both be given or both be None")
        if self.proj_a_mean is not None:
            self.proj_a_mean = np.asarray(self.proj_a_mean, dtype=np.float32).reshape(-1)
            self.proj_a_components = np.asarray(self.proj_a_components, dtype=np.float32)
            if self.proj_a_components.shape != (self.weight.shape[0], self.proj_a_mean.shape[0]):
                raise ValueError(f"proj_a_components has shape {self.proj_a_components.shape}, expected "
                                 f"{(self.weight.shape[0], self.proj_a_mean.shape[0])}")
        if self.mean_a.shape[0] != self.weight.shape[0] or self.mean_b.shape[0] != self.weight.shape[1]:
            raise ValueError(f"means {self.mean_a.shape}, {self.mean_b.shape} do not fit weight {self.weight.shape}")

    @property
    def d_a(self) -> int:
        """Dimension of raw A rows."""
        return int(self.weight.shape[0] if self.proj_a_mean is None else self.proj_a_mean.shape[0])

    @property
    def d_b(self) -> int:
        return int(self.weight.shape[1])

    @staticmethod
    def _rows(x, dim: int, side: str) -> tuple[np.ndarray, bool]:
        x = np.asarray(x, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None]
        if x.ndim != 2 or x.shape[1] != dim:
            raise ValueError(f"side {side} expects rows of dimension {dim}, got shape {x.shape}")
        return x, single

    def transform_a(self, x) -> np.ndarray:
        """Raw A rows ``[n, d_A]`` (or one row ``[d_A]``) -> ``[n, d_B]`` unit-length rows in B's coordinates."""
        x, single = self._rows(x, self.d_a, "A")
        z = _l2(x)
        if self.proj_a_mean is not None:
            z = (z - self.proj_a_mean) @ self.proj_a_components.T
        out = _l2(z - self.mean_a) @ self.weight
        return out[0] if single else out

    def transform_b(self, y) -> np.ndarray:
        """Raw B rows ``[m, d_B]`` (or one row) -> the same coordinates, unit length."""
        y, single = self._rows(y, self.d_b, "B")
        out = _l2(_l2(y) - self.mean_b)
        return out[0] if single else out

    # ------------------------------------------------------------------ storage
    def arrays(self) -> dict[str, np.ndarray]:
        out = {"weight": self.weight, "mean_a": self.mean_a, "mean_b": self.mean_b}
        if self.proj_a_mean is not None:
            out["proj_a_mean"] = self.proj_a_mean
            out["proj_a_components"] = self.proj_a_components
        return out

    def save_arrays(self, directory: Path) -> Path:
        path = Path(directory) / TRANSFORM_FILE
        with path.open("wb") as f:
            np.savez(f, **self.arrays())
        return path

    @classmethod
    def load(cls, name_or_path, seed: int | None = None, root: Path | None = None) -> Alignment:
        """Load ``<root>/<name>/seed_<seed>/``, or a seed folder given as a path.

        With ``seed=None`` the alignment must have exactly one finished seed. Unfinished ``.partial`` folders are
        never loaded.
        """
        path = Path(name_or_path)
        if not (path / TRANSFORM_FILE).is_file():
            base = alignment_dir(name_or_path, root)
            if seed is None:
                seeds = finished_seeds(base)
                if len(seeds) != 1:
                    raise ValueError(f"{base}: pass seed=..., finished seeds: {seeds}")
                seed = seeds[0]
            path = base / seed_dir_name(seed)
        if PARTIAL_MARK in path.name:
            raise ValueError(f"{path} is an unfinished alignment")
        if not (path / TRANSFORM_FILE).is_file():
            raise FileNotFoundError(f"no stored alignment at {path}")
        with np.load(path / TRANSFORM_FILE) as data:
            arrays = {k: data[k] for k in data.files}
        info_path = path / INFO_FILE
        info = json.loads(info_path.read_text()) if info_path.is_file() else {}
        return cls(
            arrays["weight"], arrays["mean_a"], arrays["mean_b"],
            arrays.get("proj_a_mean"), arrays.get("proj_a_components"), info, path,
        )
