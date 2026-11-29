"""Write and check stored alignments (PRD section 5) and the run record (PRD section 7).

Stored alignment: one ``projection.json`` for what all seeds share (PRD 5.5), and one folder per seed::

    <alignments root>/<name>/projection.json
    <alignments root>/<name>/seed_<seed>/
        transform.npz  alignment.json  rows_a.parquet  rows_b.parquet

A fit writes into ``seed_<seed>.partial-<host>-<pid>`` and renames it when all four files are written, so two
processes fitting the same seed never write into the same folder, and a killed run leaves only a ``.partial`` folder
that loaders ignore. Such a folder exists only while the four files are written (seconds), so one older than
``STALE_SECONDS`` is left over from a killed run and is removed by ``recover_stale``.

``--overwrite`` swaps folders: ``seed_<n>`` -> ``seed_<n>.old-<host>-<pid>`` (its mtime is set to the swap time),
new folder -> ``seed_<n>``, then the old one is deleted. SIGTERM is blocked during the swap. If the process dies
in between anyway (SIGKILL), ``recover_stale`` puts an abandoned ``.old-*`` folder back when ``seed_<n>`` is missing.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path

import pandas as pd

from alignment_pipeline import UPSTREAM_COMMIT, UPSTREAM_REPOSITORY
from alignment_pipeline.features import ROW_TABLES, UNIT_FILES, store_root
from alignment_pipeline.transform import (
    INFO_FILE, NORM_FLOOR, PARTIAL_MARK, TRANSFORM_FILE, Alignment, seed_dir_name,
)

SCHEMA_VERSION = 1
ROWS_FILES = {"a": "rows_a.parquet", "b": "rows_b.parquet"}
OUTPUT_FILES = (TRANSFORM_FILE, INFO_FILE, *ROWS_FILES.values())
STAGE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = STAGE_DIR.parents[1]
IDENTITY_FIELDS = ("modality", "dataset", "unit", "model", "layer")  # what the name encodes, per source
STALE_SECONDS = 3600  # a swap or a write takes seconds; anything older was left by a killed process


PROJECTION_FILE = "projection.json"
PROJECTION_SCHEMA_VERSION = 1
EMBEDDING_META_SKIP = ("layers", "dims", "checks")  # per-layer lists and checks; the layer used is in the record
SHAPE_FIELDS = ("d_a", "d_b", "d_a_mapped", "projection_applied")  # from the fit, the same for every seed


class ExistingAlignmentMismatch(RuntimeError):
    """A finished folder exists for this name and seed, but it was fitted from something else."""


class ProjectionMismatch(ExistingAlignmentMismatch):
    """``projection.json`` exists for this name, but it describes other inputs."""


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def git_state(repo: Path = REPO_DIR) -> dict:
    def run(*cmd):
        return subprocess.run(["git", "-C", str(repo), *cmd], capture_output=True, text=True, timeout=30,
                              check=True).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def library_versions() -> dict:
    import importlib.metadata as md
    import platform

    versions = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "scikit-learn", "torch", "pylibmgm", "pandas", "pyarrow"):
        try:
            versions[package] = md.version(package)
        except md.PackageNotFoundError:
            versions[package] = None
    return versions


def cpu_info() -> dict:
    """Recorded with every fit: results are bit-reproducible only for the same thread count and CPU kernels."""
    from unpaired_rosetta.determinism import FIT_THREADS

    model = None
    try:
        with open("/proc/cpuinfo") as f:
            model = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), None)
    except OSError:
        pass
    return {"model": model, "torch_threads": FIT_THREADS, "mkl_cbwr": os.environ.get("MKL_CBWR"),
            "aten_cpu_capability": os.environ.get("ATEN_CPU_CAPABILITY")}


def slurm_ids() -> dict:
    keys = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NODELIST")
    return {k.lower(): os.environ[k] for k in keys if k in os.environ}


def side_summary(side_config, resolved) -> dict:
    return {
        "modality": resolved[0].source.modality,
        "model": resolved[0].source.model,
        "layer": resolved[0].layer,
        "layer_requested": side_config.layer,
        "sources": [{**r.identity(), "layer_file": str(r.layer_path), "row_table": str(r.row_table_path)}
                    for r in resolved],
    }


def build_info(name: str, config, resolved_a, resolved_b, seed: int, fingerprint: dict, fit_info: dict,
               n_zero_rows: dict, num_workers: int) -> dict:
    git = git_state()
    return {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "method": config.method,
        "params": dict(config.params),
        "seed": int(seed),
        "a": side_summary(config.a, resolved_a),
        "b": side_summary(config.b, resolved_b),
        **fit_info,
        "n_zero_rows_a": int(n_zero_rows["a"]),
        "n_zero_rows_b": int(n_zero_rows["b"]),
        "fingerprint": fingerprint,
        "repo_git_commit": git["commit"],
        "repo_git_dirty": git["dirty"],
        "upstream": {"repository": UPSTREAM_REPOSITORY, "commit": UPSTREAM_COMMIT},
        "versions": library_versions(),
        "num_workers": int(num_workers),
        "cpu": cpu_info(),
        "host": socket.gethostname(),
        "slurm": slurm_ids(),
        "created": now_utc(),
    }


def check_existing(seed_dir: Path, fingerprint: dict) -> None:
    """Return if the finished ``seed_dir`` was fitted from ``fingerprint``; raise ``ExistingAlignmentMismatch`` else."""
    missing = [f for f in OUTPUT_FILES if not (seed_dir / f).is_file()]
    if missing:
        raise ExistingAlignmentMismatch(f"{seed_dir} is incomplete (missing {missing}); rerun with --overwrite")
    try:
        info = json.loads((seed_dir / INFO_FILE).read_text())
    except (OSError, ValueError) as error:
        raise ExistingAlignmentMismatch(f"{seed_dir}/{INFO_FILE} is unreadable ({error}); rerun with --overwrite")
    stored = info.get("fingerprint") if isinstance(info, dict) else None
    if stored == fingerprint:
        return

    def what(fp):
        if not isinstance(fp, dict):
            return None
        sides = {s: [{k: src.get(k) for k in IDENTITY_FIELDS} for src in fp.get(s, [])] for s in ("a", "b")}
        return {"method": fp.get("method"), "params": fp.get("params"), "seed": fp.get("seed"), **sides}

    if what(stored) != what(fingerprint):
        raise ExistingAlignmentMismatch(
            f"{seed_dir} holds a different fit under the same name (name collision): stored {what(stored)}, "
            f"requested {what(fingerprint)}"
        )
    raise ExistingAlignmentMismatch(
        f"{seed_dir} was fitted from other store contents (rows, dimensions or meta.json changed since): stored "
        f"{stored.get('a')} / {stored.get('b')}; rerun with --overwrite to refit"
    )


class _SigtermDeferred:
    """Hold SIGTERM back while folders are swapped; a SIGTERM that arrives meanwhile is handled when the block ends.

    Done by swapping the Python-level handler, not with ``pthread_sigmask``: a mask only covers the calling thread,
    and with torch or OpenMP threads around the kernel delivers the signal to another thread, after which Python
    still runs the handler in the main thread, mid-swap. Python handlers always run in the main thread, so
    replacing the handler is enough. Outside the main thread (no handler can be set) nothing is deferred.
    """

    def __enter__(self):
        self.pending = None
        try:
            self.previous = signal.signal(signal.SIGTERM, self._defer)
        except ValueError:  # not the main thread
            self.previous = None
        return self

    def _defer(self, signum, frame):
        self.pending = (signum, frame)

    def __exit__(self, *exc):
        if self.previous is None:
            return False
        signal.signal(signal.SIGTERM, self.previous)
        if self.pending is not None:
            if callable(self.previous):
                self.previous(*self.pending)  # e.g. raises Terminated, now that the swap is complete
            elif self.previous == signal.SIG_DFL:
                os.kill(os.getpid(), signal.SIGTERM)  # the default action: terminate, as without the block
        return False


def _write_rows(path: Path, rows: pd.DataFrame) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("source", pa.int64()), ("dataset", pa.string()), ("unit", pa.string()),
                        ("row", pa.int64()), ("key", pa.string())])
    pq.write_table(pa.Table.from_pandas(rows, schema=schema, preserve_index=False), path)


def write_alignment(seed_dir: Path, alignment: Alignment, info: dict, rows_a: pd.DataFrame, rows_b: pd.DataFrame,
                    overwrite: bool = False) -> bool:
    """Write the four files of one seed. Returns False (and writes nothing) if another process finished the same
    folder first and ``overwrite`` is off; the caller then checks that folder with ``check_existing``."""
    seed_dir = Path(seed_dir)
    seed_dir.parent.mkdir(parents=True, exist_ok=True)
    recover_stale(seed_dir)
    tag = f"{socket.gethostname()}-{os.getpid()}"
    tmp = seed_dir.with_name(f"{seed_dir.name}{PARTIAL_MARK}-{tag}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        alignment.save_arrays(tmp)
        (tmp / INFO_FILE).write_text(json.dumps(info, indent=1) + "\n")
        _write_rows(tmp / ROWS_FILES["a"], rows_a)
        _write_rows(tmp / ROWS_FILES["b"], rows_b)
        with _SigtermDeferred():
            if seed_dir.exists():
                if not overwrite:
                    shutil.rmtree(tmp)
                    return False
                return _swap(seed_dir, tmp, seed_dir.with_name(f"{seed_dir.name}.old-{tag}"))
            try:
                os.rename(tmp, seed_dir)
            except OSError:  # another process renamed its folder into place between our check and our rename
                if not seed_dir.exists():
                    raise
                shutil.rmtree(tmp)
                return False
            return True
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise


def _swap(seed_dir: Path, new: Path, old: Path) -> bool:
    """Replace ``seed_dir`` by ``new``, keeping the previous folder until the new one is in place."""
    os.rename(seed_dir, old)
    try:
        os.utime(old)  # a rename keeps the old fit's mtime; recover_stale must see the swap time
        os.rename(new, seed_dir)
    except BaseException:
        if seed_dir.exists():  # another --overwrite run put its folder in place first: keep that one
            shutil.rmtree(old, ignore_errors=True)
        else:  # failed between the two renames: put the old result back
            os.rename(old, seed_dir)
        raise
    shutil.rmtree(old, ignore_errors=True)
    return True


def recover_stale(seed_dir: Path, max_age: float = STALE_SECONDS) -> dict:
    """Clean up after killed processes, for one seed. Only folders older than ``max_age`` seconds are touched:

    - ``seed_<n>.partial-*``: deleted (a write that never finished);
    - ``seed_<n>.old-*``: if ``seed_<n>`` is missing, the newest is renamed back to ``seed_<n>`` (an overwrite died
      between its two renames); every other one is deleted.
    """
    seed_dir = Path(seed_dir)
    now = time.time()
    result = {"removed": [], "restored": None}

    def stale(prefix):
        found = []
        for path in seed_dir.parent.glob(f"{seed_dir.name}{prefix}*"):
            try:
                if now - path.stat().st_mtime > max_age:
                    found.append(path)
            except FileNotFoundError:  # handled by another process meanwhile
                pass
        return found

    olds = sorted(stale(".old-"), key=lambda p: p.stat().st_mtime if p.exists() else 0)
    if olds and not seed_dir.exists():
        try:
            os.rename(olds[-1], seed_dir)
            result["restored"] = olds.pop()
        except OSError:  # another process restored or wrote it first
            pass
    for path in stale(f"{PARTIAL_MARK}-") + olds:
        shutil.rmtree(path, ignore_errors=True)
        result["removed"].append(path)
    return result


# ---------------------------------------------------------------------------------------------- projection.json
def seedless(fingerprint: dict) -> dict:
    """A seed's fingerprint without the seed: what all seeds of one alignment share."""
    return {k: v for k, v in fingerprint.items() if k != "seed"}


def source_record(r) -> dict:
    """One source with everything a reader needs to reproduce its rows: the identity, the files, how the embedding
    was made (meta.json without the per-layer lists) and how the unit was made (window.json or list.json)."""
    modality = r.source.modality
    unit_key = UNIT_FILES[modality][0]
    return {
        **r.identity(),
        "layer_file": str(r.layer_path),
        "row_table": str(r.row_table_path),
        "key_column": ROW_TABLES[modality][1],
        "embedding": {k: v for k, v in r.meta.items() if k not in EMBEDDING_META_SKIP},
        unit_key: r.unit_meta,
    }


def projection_side(side_config, resolved) -> dict:
    return {
        "modality": resolved[0].source.modality,
        "model": resolved[0].source.model,
        "layer": resolved[0].layer,
        "layer_requested": side_config.layer,
        "dim": resolved[0].dim,
        "n_rows": sum(r.n_rows for r in resolved),
        "sources": [source_record(r) for r in resolved],
    }


def build_projection(name: str, config, resolved_a, resolved_b, fingerprint: dict, shapes: dict) -> dict:
    """The content of ``projection.json``. It depends only on the config, the store and the fit's shapes, so every
    seed of one alignment writes the same bytes. ``shapes`` holds ``SHAPE_FIELDS`` (from a fit or a seed's
    alignment.json)."""
    return {
        "schema_version": PROJECTION_SCHEMA_VERSION,
        "name": name,
        "method": config.method,
        "params": dict(config.params),
        "store_root": str(store_root()),
        "a": projection_side(config.a, resolved_a),
        "b": projection_side(config.b, resolved_b),
        **{k: shapes[k] for k in SHAPE_FIELDS},
        "fingerprint": seedless(fingerprint),
        "seeds": {
            "folder": "seed_<seed>",
            "files": list(OUTPUT_FILES),
            "belongs_here_if": "alignment.json 'fingerprint' without 'seed' equals 'fingerprint' above",
            "unfinished": f"folders with '{PARTIAL_MARK}' or '.old-' in the name; never read them",
        },
        "transform": {
            "file": TRANSFORM_FILE,
            "arrays": ["weight [d_a_mapped, d_b]", "mean_a [d_a_mapped]", "mean_b [d_b]",
                       "proj_a_mean [d_a] and proj_a_components [d_a_mapped, d_a], only if projection_applied"],
            "a": "transform_a(x) = l2(P(l2(x)) - mean_a) @ weight, P(z) = (z - proj_a_mean) @ proj_a_components.T "
                 "if projection_applied else z",
            "b": "transform_b(y) = l2(l2(y) - mean_b)",
            "l2": f"each row divided by max(its Euclidean norm, {NORM_FLOOR})",
            "score": "cosine similarity = transform_a(x) @ transform_b(y).T; inputs are raw store rows (any float)",
        },
        "upstream": {"repository": UPSTREAM_REPOSITORY, "commit": UPSTREAM_COMMIT},
    }


def shapes_of_seed(seed_dir: Path) -> dict:
    """``SHAPE_FIELDS`` from a finished seed's alignment.json (for writing projection.json without a fit)."""
    info = json.loads((Path(seed_dir) / INFO_FILE).read_text())
    return {k: info[k] for k in SHAPE_FIELDS}


def check_projection(alignment_dir: Path, fingerprint: dict) -> str:
    """``absent``, ``current`` or ``stale`` (same inputs, other content: rewritten on the next write). Raises
    ``ProjectionMismatch`` if the file describes other inputs. An unreadable file counts as stale: it is derived."""
    path = Path(alignment_dir) / PROJECTION_FILE
    if not path.is_file():
        return "absent"
    try:
        existing = json.loads(path.read_text())
    except (OSError, ValueError):
        return "stale"
    stored = existing.get("fingerprint") if isinstance(existing, dict) else None
    if stored is not None and stored != seedless(fingerprint):
        raise ProjectionMismatch(f"{path} describes other inputs (name collision or changed store entries): stored "
                                 f"{stored}; rerun with --overwrite")
    return "current" if stored is not None else "stale"


def write_projection(alignment_dir: Path, projection: dict, overwrite: bool = False) -> str:
    """Write ``projection.json`` atomically. Returns ``written`` or ``unchanged``. Refuses (``ProjectionMismatch``)
    to replace a file that describes other inputs unless ``overwrite``."""
    path = Path(alignment_dir) / PROJECTION_FILE
    text = json.dumps(projection, indent=1) + "\n"
    if path.is_file():
        if not overwrite:
            check_projection(alignment_dir, projection["fingerprint"])
        try:
            if path.read_text() == text:
                return "unchanged"
        except OSError:
            pass
    _atomic_write(path, text)
    return "written"


# ---------------------------------------------------------------------------------------------- run record
def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}-{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def run_dir_for(runs_root: Path, date: str, name: str) -> Path:
    return Path(runs_root) / f"{date}_{name}"


def write_run_record(run_dir: Path, config_text: str, name: str, alignment_dir: Path, seeds, resolved: dict) -> None:
    """Files shared by all seeds of one run: the config as given and what it resolved to."""
    _atomic_write(run_dir / "config.yaml", config_text)
    _atomic_write(run_dir / "run.json", json.dumps({
        "name": name,
        "output": str(alignment_dir),
        "seeds": list(seeds),
        "a": resolved["a"],
        "b": resolved["b"],
    }, indent=1) + "\n")


def seed_status_path(run_dir: Path, seed: int) -> Path:
    return run_dir / "seeds" / f"{seed_dir_name(seed)}.jsonl"


def append_seed_status(run_dir: Path, seed: int, status: dict) -> None:
    """Append one event (running, done, skipped, failed) to the seed's log: one file per seed, so Slurm array
    tasks never write the same file, and append-only, so a later rerun never erases the record of the fit."""
    path = seed_status_path(run_dir, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(status, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o664)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def read_seed_status(run_dir: Path, seed: int) -> list[dict]:
    path = seed_status_path(run_dir, seed)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
