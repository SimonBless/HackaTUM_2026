"""Feature sources: read embeddings from the shared store, check them, and concatenate one side (PRD sections 3.1-3.3).

Store layout (the same for audio and text, except the row table)::

    <root>/<modality>/<dataset>/<unit>/<row table>              row i <-> row i of every layer file
    <root>/<modality>/<dataset>/<unit>/<model>/layer_<kk>.npy   float16 [n_rows, dim], raw
    <root>/<modality>/<dataset>/<unit>/<model>/meta.json        layers, default_layer, last_layer, dims, ...
    <root>/<modality>/<dataset>/<unit>/window.json | list.json  how the unit was made (UNIT_FILES), if present

``unit`` is the window for audio (whole, 1s, ...) and the text list for text (labels, ...). The row table and the
column that identifies a row are, per modality (``ROW_TABLES``):

    audio   windows.parquet   key    (the webdataset sample a window was cut from)
    text    texts.parquet     text   (the text itself)

Only the columns ``row`` and that key column are read, so this module cannot see labels.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_STORE_ROOT = os.path.expanduser("~/embeddings")
ROW_TABLES = {"audio": ("windows.parquet", "key"), "text": ("texts.parquet", "text")}  # file, key column
# per modality: (record key in projection.json, file in the unit folder): the window rule of an audio unit, the
# YAML sources of a text list
UNIT_FILES = {"audio": ("window", "window.json"), "text": ("text_list", "list.json")}
MODALITIES = tuple(ROW_TABLES)
NORM_FLOOR = 1e-10  # as unpaired_rosetta.linalg
# letters and digits, joined by single underscores: no '+', '.', '-', '__', no leading or trailing '_' (PRD 5.1)
NAME_PART = re.compile(r"^[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*$")
LAYER_ALIASES = ("default", "last")


def store_root() -> Path:
    """Root of the embedding store: ``$HK_WORK``, default ``~/embeddings``. Read on every call."""
    return Path(os.environ.get("HK_WORK", DEFAULT_STORE_ROOT))


def check_name_part(kind: str, value) -> str:
    if not isinstance(value, str) or not NAME_PART.match(value):
        raise ValueError(
            f"{kind} {value!r} is not allowed: use letters and digits joined by single underscores "
            "(no '+', '.', '-', '__', no leading or trailing '_'), because names are joined into the alignment name"
        )
    return value


def normalize_layer(layer) -> int | str:
    """``default``, ``last`` or a non-negative int (a digit string counts as an int). ``bool`` is refused."""
    if isinstance(layer, bool):
        raise ValueError(f"layer must be an integer, 'default' or 'last', got {layer!r}")
    if isinstance(layer, (int, np.integer)):
        if layer < 0:
            raise ValueError(f"layer must be >= 0, got {layer}")
        return int(layer)
    if isinstance(layer, str):
        if layer in LAYER_ALIASES:
            return layer
        if layer.isdigit():
            return int(layer)
    raise ValueError(f"layer must be an integer, 'default' or 'last', got {layer!r}")


@dataclass(frozen=True)
class FeatureSource:
    """One array in the store. ``layer`` is an int, ``default`` or ``last``."""

    modality: str
    dataset: str
    unit: str
    model: str
    layer: int | str = "default"

    def __post_init__(self) -> None:
        if self.modality not in MODALITIES:
            raise ValueError(f"modality must be one of {MODALITIES}, got {self.modality!r}")
        check_name_part("dataset", self.dataset)
        check_name_part("unit", self.unit)
        check_name_part("model", self.model)
        object.__setattr__(self, "layer", normalize_layer(self.layer))

    def unit_dir(self, root: Path | None = None) -> Path:
        return (store_root() if root is None else Path(root)) / self.modality / self.dataset / self.unit

    def model_dir(self, root: Path | None = None) -> Path:
        return self.unit_dir(root) / self.model

    def label(self) -> str:
        return f"{self.modality}/{self.dataset}/{self.unit}/{self.model}"


@dataclass(frozen=True)
class ResolvedSource:
    """A source whose layer is resolved to a number and whose files were found and checked (headers only)."""

    source: FeatureSource
    layer: int
    n_rows: int
    dim: int
    layer_path: Path
    row_table_path: Path
    meta: dict
    unit_meta: dict | None = None  # window.json (audio) or list.json (text) of the unit folder; None if absent

    def identity(self) -> dict:
        """What identifies the stored data of this source: recorded in alignment.json and checked on reruns."""
        return {
            "modality": self.source.modality,
            "dataset": self.source.dataset,
            "unit": self.source.unit,
            "model": self.source.model,
            "layer": self.layer,
            "n_rows": self.n_rows,
            "dim": self.dim,
            "meta_created": self.meta.get("created"),
            "meta_git_commit": self.meta.get("git_commit"),
        }


def _read_meta(model_dir: Path, source: FeatureSource) -> dict:
    meta_path = model_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{source.label()}: no meta.json in {model_dir}")
    with meta_path.open() as f:
        meta = json.load(f)
    if not isinstance(meta, dict) or "layers" not in meta:
        raise ValueError(f"{source.label()}: {meta_path} has no 'layers' list")
    return meta


def _resolve_layer(source: FeatureSource, meta: dict) -> int:
    stored = [int(k) for k in meta["layers"]]
    if source.layer in LAYER_ALIASES:
        field = f"{source.layer}_layer"
        if field not in meta:
            raise ValueError(f"{source.label()}: layer {source.layer!r} requested but meta.json has no {field!r}")
        layer = int(meta[field])
    else:
        layer = int(source.layer)
    if layer not in stored:
        raise ValueError(f"{source.label()}: layer {layer} is not stored (stored layers: {stored})")
    return layer


def resolve(source: FeatureSource, root: Path | None = None) -> ResolvedSource:
    """Find the files of ``source``, resolve its layer, and check shapes. Reads only meta.json and the .npy header."""
    model_dir = source.model_dir(root)
    if not model_dir.is_dir():
        partial = model_dir.with_name(model_dir.name + ".partial")
        if partial.exists():
            raise ValueError(f"{source.label()}: only an unfinished store entry exists ({partial}); wait for it")
        raise FileNotFoundError(f"{source.label()}: {model_dir} does not exist")
    meta = _read_meta(model_dir, source)
    layer = _resolve_layer(source, meta)
    layer_path = model_dir / f"layer_{layer:02d}.npy"
    if not layer_path.is_file():
        raise FileNotFoundError(f"{source.label()}: {layer_path} is missing although meta.json lists layer {layer}")
    array = np.load(layer_path, mmap_mode="r")
    if array.ndim != 2:
        raise ValueError(f"{source.label()}: {layer_path} has shape {array.shape}, expected [n_rows, dim]")
    n_rows, dim = (int(s) for s in array.shape)
    if n_rows == 0:
        raise ValueError(f"{source.label()}: {layer_path} has no rows")
    for count_field in ("n_windows", "n_texts"):  # audio store / text store
        if count_field in meta and int(meta[count_field]) != n_rows:
            raise ValueError(f"{source.label()}: meta.json says {meta[count_field]} rows ({count_field}), "
                             f"{layer_path} has {n_rows}")
    dims = meta.get("dims") or {}
    if str(layer) in dims and int(dims[str(layer)]) != dim:
        raise ValueError(f"{source.label()}: meta.json says dim {dims[str(layer)]} for layer {layer}, file has {dim}")
    row_table_path = source.unit_dir(root) / ROW_TABLES[source.modality][0]
    if not row_table_path.is_file():
        raise FileNotFoundError(f"{source.label()}: row table {row_table_path} is missing")
    _check_row_table_metadata(source, row_table_path, n_rows)
    return ResolvedSource(source, layer, n_rows, dim, layer_path, row_table_path, meta,
                          _read_unit_meta(source, source.unit_dir(root)))


def _read_unit_meta(source: FeatureSource, unit_dir: Path) -> dict | None:
    path = unit_dir / UNIT_FILES[source.modality][1]
    if not path.is_file():
        return None
    try:
        with path.open() as f:
            data = json.load(f)
    except ValueError as error:
        raise ValueError(f"{source.label()}: {path} is not valid JSON ({error})") from error
    if not isinstance(data, dict):
        raise ValueError(f"{source.label()}: {path} is not a JSON object")
    return data


def _check_row_table_metadata(source: FeatureSource, path: Path, n_rows: int) -> None:
    """Row count and the 'row' column from the parquet footer only (no data), so dry runs catch a bad table."""
    import pyarrow.parquet as pq

    metadata = pq.read_metadata(path)
    if "row" not in metadata.schema.names:
        raise ValueError(f"{source.label()}: row table {path} has no 'row' column")
    if metadata.num_rows != n_rows:
        raise ValueError(f"{source.label()}: row table has {metadata.num_rows} rows, the layer file has {n_rows}")


def resolve_side(sources: list[FeatureSource], root: Path | None = None) -> list[ResolvedSource]:
    """Resolve the sources of one side, sorted by (dataset, unit), and check that they share one latent space."""
    if not sources:
        raise ValueError("a side needs at least one source")
    ordered = sorted(sources, key=lambda s: (s.dataset, s.unit))
    seen = set()
    for s in ordered:
        if (s.dataset, s.unit) in seen:
            raise ValueError(f"source {s.dataset}/{s.unit} is listed twice on one side")
        seen.add((s.dataset, s.unit))
    resolved = [resolve(s, root) for s in ordered]
    first = resolved[0]
    for r in resolved[1:]:
        for field in ("modality", "model"):
            if getattr(r.source, field) != getattr(first.source, field):
                raise ValueError(
                    f"all sources of one side must have the same {field}: {first.source.label()} vs {r.source.label()}"
                )
        if r.layer != first.layer:
            raise ValueError(
                f"all sources of one side must use the same layer: {first.source.label()} resolves to layer "
                f"{first.layer}, {r.source.label()} to layer {r.layer}"
            )
        if r.dim != first.dim:
            raise ValueError(f"dimension mismatch on one side: {first.source.label()} has {first.dim}, "
                             f"{r.source.label()} has {r.dim}")
    return resolved


def _read_rows(r: ResolvedSource) -> pd.DataFrame:
    import pyarrow.parquet as pq

    available = set(pq.read_schema(r.row_table_path).names)
    if "row" not in available:
        raise ValueError(f"{r.source.label()}: row table {r.row_table_path} has no 'row' column")
    key_column = ROW_TABLES[r.source.modality][1]
    columns = ["row"] + ([key_column] if key_column in available else [])
    table = pq.read_table(r.row_table_path, columns=columns)  # pyarrow keeps ints and nulls (pandas would not)
    if table.num_rows != r.n_rows:
        raise ValueError(f"{r.source.label()}: row table has {table.num_rows} rows, {r.layer_path.name} has {r.n_rows}")
    rows = table.column("row").to_numpy(zero_copy_only=False)
    if not np.array_equal(rows, np.arange(r.n_rows)):
        raise ValueError(f"{r.source.label()}: column 'row' of {r.row_table_path} is not 0..n-1 in order")
    if key_column in columns:
        keys = [None if k is None or (isinstance(k, float) and np.isnan(k)) else str(k)
                for k in table.column(key_column).to_pylist()]
    else:
        keys = [None] * r.n_rows
    return pd.DataFrame({"row": rows.astype(np.int64), "key": pd.Series(keys, dtype=object)})


@dataclass
class LoadedSide:
    """One side, concatenated: ``X [n, d]`` float32 with unit-length rows (zero rows stay zero) and its row list."""

    X: np.ndarray
    rows: pd.DataFrame  # columns: source, dataset, unit, row, key (one line per row of X, same order);
    # key = the modality's key column (ROW_TABLES), or None where the row table has none
    sources: list[ResolvedSource]
    n_zero_rows: int

    @property
    def modality(self) -> str:
        return self.sources[0].source.modality

    @property
    def model(self) -> str:
        return self.sources[0].source.model

    @property
    def layer(self) -> int:
        return self.sources[0].layer


def l2_rows(x: np.ndarray) -> np.ndarray:
    """Unit-length rows in float32; rows with norm below the floor are divided by the floor (as unpaired_rosetta)."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, NORM_FLOOR)


def load_side(resolved: list[ResolvedSource], chunk_rows: int = 65_536) -> LoadedSide:
    """Read, check, normalise and concatenate resolved sources, in the order given (``resolve_side`` sorts them)."""
    n_total = sum(r.n_rows for r in resolved)
    X = np.empty((n_total, resolved[0].dim), dtype=np.float32)
    tables, n_zero, offset = [], 0, 0
    for index, r in enumerate(resolved):
        rows = _read_rows(r)
        array = np.load(r.layer_path, mmap_mode="r")
        for start in range(0, r.n_rows, chunk_rows):  # float16 -> float32 before the norm: float16 squares overflow
            block = np.asarray(array[start : start + chunk_rows], dtype=np.float32)
            bad = ~np.isfinite(block).all(axis=1)
            if bad.any():
                raise ValueError(f"{r.source.label()}: {int(bad.sum())} rows with NaN or inf in {r.layer_path} "
                                 f"(first: row {start + int(np.flatnonzero(bad)[0])})")
            n_zero += int((np.linalg.norm(block, axis=1) < NORM_FLOOR).sum())
            X[offset + start : offset + start + len(block)] = l2_rows(block)
        tables.append(rows.assign(source=index, dataset=r.source.dataset, unit=r.source.unit))
        offset += r.n_rows
    table = pd.concat(tables, ignore_index=True)[["source", "dataset", "unit", "row", "key"]]
    table["source"] = table["source"].astype(np.int64)
    return LoadedSide(X, table, resolved, n_zero)
