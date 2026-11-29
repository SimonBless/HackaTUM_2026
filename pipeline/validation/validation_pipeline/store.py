"""Find and read the embeddings a cell needs.

Audio comes from the shared embedding store (read-only here; the audio stage writes it)::

    <HK_WORK>/audio/<dataset>/<window>/windows.parquet + window.json     row i <-> row i of every layer file
    <HK_WORK>/audio/<dataset>/<window>/<model>/layer_<kk>.npy            float16 [n_rows, dim], raw

The class names of a benchmark are embedded by this stage (``scripts/embed_classes.py``) into its own area::

    <HK_VALIDATION>/_classes/<benchmark>/<model>/texts.parquet           columns row, text
    <HK_VALIDATION>/_classes/<benchmark>/<model>/layer_<kk>.npy          float16 [n_classes, dim], raw, every layer
    <HK_VALIDATION>/_classes/<benchmark>/<model>/meta.json
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_STORE_ROOT = os.path.expanduser("~/embeddings")
DEFAULT_VALIDATION_ROOT = os.path.expanduser("~/embeddings/validation")
ROW_TABLE = {"audio": "windows.parquet", "text": "texts.parquet"}
CLASSES_LIST = "classes"
READY, IN_PROGRESS, MISSING = "ready", "in progress", "missing"
STALE_HOURS = 6.0  # an unfinished folder nobody has written to for this long was left by a killed job


def store_root() -> Path:
    """``$HK_WORK``, default ``~/embeddings``. Read on every call."""
    return Path(os.environ.get("HK_WORK", DEFAULT_STORE_ROOT))


def validation_root() -> Path:
    """``$HK_VALIDATION``, default ``~/embeddings/validation``: results and class-name embeddings."""
    return Path(os.environ.get("HK_VALIDATION", DEFAULT_VALIDATION_ROOT))


def classes_root() -> Path:
    return validation_root() / "_classes"


@dataclass(frozen=True)
class Entry:
    """One array: audio of a dataset in a window, or the class names of a benchmark (``dataset`` = benchmark name)."""

    modality: str
    dataset: str
    unit: str
    model: str
    layer: int

    @property
    def unit_dir(self) -> Path:
        if self.modality == "text":
            return classes_root() / self.dataset
        return store_root() / self.modality / self.dataset / self.unit

    @property
    def model_dir(self) -> Path:
        return self.unit_dir / self.model

    @property
    def layer_path(self) -> Path:
        return self.model_dir / f"layer_{int(self.layer):02d}.npy"

    @property
    def row_table_path(self) -> Path:
        return (self.model_dir if self.modality == "text" else self.unit_dir) / ROW_TABLE[self.modality]

    def label(self) -> str:
        where = f"classes/{self.dataset}" if self.modality == "text" else f"audio/{self.dataset}/{self.unit}"
        return f"{where}/{self.model} L{int(self.layer):02d}"


def state(entry: Entry) -> str:
    """``ready`` (layer file and row table exist), ``in progress`` (an unfinished folder of the model), ``missing``.

    An unfinished folder counts only while something was written into it in the last ``STALE_HOURS``: one left
    behind by a killed job must not keep a cell waiting forever.
    """
    if entry.layer_path.is_file() and entry.row_table_path.is_file():
        return READY
    if entry.unit_dir.is_dir():
        for child in entry.unit_dir.iterdir():  # audio: <model>.partial, <model>.parts; text: .<model>.tmp-<pid>
            if child.name.startswith((f"{entry.model}.part", f".{entry.model}.tmp")):
                try:
                    age = time.time() - child.stat().st_mtime
                except OSError:
                    continue
                if age <= STALE_HOURS * 3600:
                    return IN_PROGRESS
    return MISSING


def read_rows(entry: Entry) -> pd.DataFrame:
    """The row table of an entry. It does not depend on the model."""
    rows = pd.read_parquet(entry.row_table_path)
    if "row" not in rows or not np.array_equal(rows["row"].to_numpy(), np.arange(len(rows))):
        raise ValueError(f"{entry.row_table_path}: column 'row' is not 0..n-1 in order")
    return rows


def load(entry: Entry, keep=None) -> tuple[np.ndarray, pd.DataFrame]:
    """Raw rows ``[n, dim]`` as float32 (not normalised) and the row table.

    ``keep(rows) -> bool mask`` selects rows before the array is read, so a benchmark that lists a few thousand
    recordings of a large dataset reads only those.
    """
    array = np.load(entry.layer_path, mmap_mode="r")
    rows = read_rows(entry)
    if array.ndim != 2 or len(rows) != array.shape[0]:
        raise ValueError(f"{entry.label()}: {entry.layer_path.name} has shape {array.shape}, the row table "
                         f"{len(rows)} rows")
    if keep is not None:
        mask = np.asarray(keep(rows), dtype=bool)
        rows = rows[mask].reset_index(drop=True)
        x = np.asarray(array[np.flatnonzero(mask)], dtype=np.float32)
    else:
        x = np.asarray(array, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"{entry.label()}: NaN or inf in {entry.layer_path}")
    return x, rows


CHUNK_ROWS = 65_536


@dataclass
class Rows:
    """Rows of one array, read in chunks so that a large dataset never has to fit in memory."""

    array: np.ndarray  # the layer file, memory-mapped
    index: np.ndarray | None  # the rows to use, in order; None = all
    label: str

    def __len__(self) -> int:
        return int(self.array.shape[0] if self.index is None else len(self.index))

    def chunks(self, size: int = CHUNK_ROWS):
        """Yield ``(start, x)``: consecutive blocks of the used rows as float32."""
        for start in range(0, len(self), size):
            rows = slice(start, start + size) if self.index is None else self.index[start:start + size]
            x = np.asarray(self.array[rows], dtype=np.float32)
            if not np.isfinite(x).all():
                raise ValueError(f"{self.label}: NaN or inf in the stored embedding")
            yield start, x

    def read(self) -> np.ndarray:
        return np.concatenate([x for _, x in self.chunks()])


def open_rows(entry: Entry, keep=None) -> tuple[Rows, pd.DataFrame]:
    """Like ``load``, but the array stays on disk: ``Rows`` and the row table of the used rows."""
    array = np.load(entry.layer_path, mmap_mode="r")
    rows = read_rows(entry)
    if array.ndim != 2 or len(rows) != array.shape[0]:
        raise ValueError(f"{entry.label()}: {entry.layer_path.name} has shape {array.shape}, the row table "
                         f"{len(rows)} rows")
    index = None
    if keep is not None:
        mask = np.asarray(keep(rows), dtype=bool)
        index, rows = np.flatnonzero(mask), rows[mask].reset_index(drop=True)
    return Rows(array, index, entry.label()), rows


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def created(entry: Entry) -> str | None:
    """When the entry was embedded (``meta.json``); part of a result's fingerprint."""
    return read_json(entry.model_dir / "meta.json").get("created")


def window_rule(entry: Entry) -> dict:
    """Length and stride of an audio window (``window.json``), for the result record."""
    info = read_json(entry.unit_dir / "window.json")
    return {k: info.get(k) for k in ("length_s", "hop_s", "rule")}
