"""A benchmark: labelled recordings of one audio dataset, and the class names as texts (PRD section 4).

Two forms, one YAML file each in ``benchmarks/``:

    dataset: zebra_finch            # audio dataset in the store
    label: behavior_label           # every recording, labelled by this column of windows.parquet
    classes: [...]                  # optional: keep only these classes

    dataset: meerkat
    recordings: meerkat_call_types.csv    # an explicit list: columns key, label (file next to the YAML)

The class names are the label strings exactly as they are. Nothing is reworded.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from validation_pipeline import STAGE_DIR

BENCHMARKS_DIR = STAGE_DIR / "benchmarks"
NAME = re.compile(r"^[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*$")
KNOWN_FIELDS = {"dataset", "label", "recordings", "classes"}


@dataclass(frozen=True)
class Benchmark:
    name: str
    dataset: str
    label: str | None  # column of the row table, or None when the recordings are listed in a file
    recordings_file: Path | None  # CSV with columns key, label
    classes: tuple[str, ...] | None
    sha256: str  # of the YAML and, if there is one, the recordings file

    @property
    def labelled_by(self) -> str:
        return f"column {self.label!r}" if self.label else f"list {self.recordings_file.name}"


def list_benchmarks(directory: Path | None = None) -> list[str]:
    return sorted(p.stem for p in (directory or BENCHMARKS_DIR).glob("*.yaml"))


def load_benchmark(name_or_path, directory: Path | None = None) -> Benchmark:
    path = Path(name_or_path)
    if path.suffix != ".yaml":
        path = (directory or BENCHMARKS_DIR) / f"{name_or_path}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"no benchmark file {path}")
    if not NAME.match(path.stem):
        raise ValueError(f"benchmark name {path.stem!r}: use letters and digits joined by single underscores")
    config = yaml.safe_load(path.read_text()) or {}
    unknown = set(config) - KNOWN_FIELDS
    if unknown or "dataset" not in config or ("label" in config) == ("recordings" in config):
        raise ValueError(f"{path}: needs 'dataset' and either 'label' or 'recordings', optional 'classes'; "
                         f"unknown fields: {sorted(unknown)}")
    classes = config.get("classes")
    if classes is not None:
        classes = tuple(str(c) for c in classes)
        if len(set(classes)) != len(classes) or not classes:
            raise ValueError(f"{path}: 'classes' is empty or has duplicates")
    digest = hashlib.sha256(path.read_bytes())
    recordings_file = None
    if "recordings" in config:
        recordings_file = path.parent / str(config["recordings"])
        if not recordings_file.is_file():
            raise FileNotFoundError(f"{path}: recordings file {recordings_file} does not exist")
        digest.update(recordings_file.read_bytes())
    return Benchmark(path.stem, str(config["dataset"]), None if recordings_file else str(config["label"]),
                     recordings_file, classes, digest.hexdigest())


@dataclass
class Recordings:
    """The recordings of a benchmark: one line per recording."""

    keys: np.ndarray  # [n] recording ids (the webdataset sample)
    labels: np.ndarray  # [n] label strings, None where the recording has no label
    classes: list[str]  # class names = class texts, sorted
    y: np.ndarray  # [n] class index, -1 = not scored
    listed: bool = False  # True: an explicit list; audio rows of other recordings are left out

    @property
    def n_unlabelled(self) -> int:
        return int(sum(label is None for label in self.labels))

    @property
    def n_other_label(self) -> int:
        """Labelled recordings whose label is not one of the benchmark's classes."""
        return int((self.y < 0).sum()) - self.n_unlabelled


def _finish(benchmark: Benchmark, keys: np.ndarray, labels: np.ndarray, listed: bool) -> Recordings:
    present = sorted({v for v in labels if v is not None})
    if benchmark.classes is None:
        classes = present
    else:
        absent = [c for c in benchmark.classes if c not in present]
        if absent:
            raise ValueError(f"benchmark {benchmark.name}: classes {absent} do not occur among the labels "
                             f"({benchmark.labelled_by}; values: {present})")
        classes = sorted(benchmark.classes)
    if len(classes) < 2:
        raise ValueError(f"benchmark {benchmark.name}: fewer than two classes")
    index = {c: i for i, c in enumerate(classes)}
    y = np.array([index.get(v, -1) for v in labels], dtype=np.int64)
    return Recordings(keys, labels, classes, y, listed)


def recordings(benchmark: Benchmark, whole_rows: pd.DataFrame) -> Recordings:
    """``whole_rows``: the dataset's ``whole`` row table (one line per recording)."""
    store_keys = whole_rows["key"].astype(str).to_numpy()
    if len(set(store_keys)) != len(store_keys):
        raise ValueError(f"benchmark {benchmark.name}: the 'whole' row table of {benchmark.dataset} repeats a key")
    if benchmark.recordings_file is not None:
        listed = pd.read_csv(benchmark.recordings_file, dtype=str, keep_default_na=False)
        if list(listed.columns) != ["key", "label"] or listed["key"].duplicated().any() or (listed == "").any().any():
            raise ValueError(f"{benchmark.recordings_file}: needs the columns key, label, no empty cell and no "
                             "repeated key")
        missing = sorted(set(listed["key"]) - set(store_keys))
        if missing:
            raise ValueError(f"benchmark {benchmark.name}: {len(missing)} listed recordings are not in dataset "
                             f"{benchmark.dataset}, e.g. {missing[:3]}")
        return _finish(benchmark, listed["key"].to_numpy(), listed["label"].to_numpy(dtype=object), True)
    if benchmark.label not in whole_rows:
        raise ValueError(f"benchmark {benchmark.name}: the row table of {benchmark.dataset} has no column "
                         f"{benchmark.label!r}")
    raw = whole_rows[benchmark.label].tolist()
    if any(isinstance(v, (list, tuple, np.ndarray)) for v in raw):
        raise ValueError(f"benchmark {benchmark.name}: column {benchmark.label!r} holds lists; one label per "
                         "recording is needed (list the recordings in a file instead)")
    labels = np.array([None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in raw],
                      dtype=object)
    return _finish(benchmark, store_keys, labels, False)
