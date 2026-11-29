"""Results of a cell, claims, and the summary over seeds (PRD sections 7 and 8).

    <root>/<projection name>/<benchmark name>/
        seed_<seed>/metrics.json                    one block per mode, and the fingerprint of the inputs
        seed_<seed>/per_recording_<mode>.parquet
        summary.json                                per mode: mean and std over seeds
        claim.json                                  which agent is working on the cell
"""

from __future__ import annotations

import datetime as dt
import getpass
import json
import os
import shutil
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd

from validation_pipeline.projection import seed_identity
from validation_pipeline.store import validation_root  # noqa: F401  (re-exported)

CLAIM_HOURS = 6.0
VERSION = 2


def cell_dir(projection: str, benchmark: str) -> Path:
    return validation_root() / projection / benchmark


def agent_id(given: str | None = None) -> str:
    """Who holds a claim: ``--agent``, else ``$HK_AGENT``, else a name of this process only.

    The fallback is unique per process on purpose: two agents that were given no name must not look like one agent,
    or neither would be kept out of the other's cell.
    """
    return given or os.environ.get("HK_AGENT") or f"{getpass.getuser()}@{socket.gethostname()}:{os.getpid()}"


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ results
def fingerprint(seed: dict, benchmark_sha256: str, entries: dict[str, str | None]) -> dict:
    """The inputs a seed's result depends on: the stored map (``projection.seed_identity``), the benchmark file,
    and when each embedding was made. A result is reused only while this is unchanged."""
    return {"version": VERSION, "projection": seed, "benchmark_sha256": benchmark_sha256, "embeddings": entries}


def expected_fingerprints(projection, seeds: list[int], benchmark_sha256: str,
                          entries: dict[str, str | None]) -> dict[int, dict]:
    """The current fingerprint of every seed, to tell stored results that are still valid from stale ones."""
    return {seed: fingerprint(seed_identity(projection, seed), benchmark_sha256, entries) for seed in seeds}


def read_seed(cell: Path, seed: int) -> dict | None:
    try:
        return json.loads((cell / f"seed_{seed}" / "metrics.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None


def seed_done(cell: Path, seed: int, expected: dict, n_control: int | None = None) -> bool:
    """A stored result for the same inputs (and, if given, the same number of control maps)."""
    stored = read_seed(cell, seed)
    if stored is None or stored.get("fingerprint") != expected:
        return False
    return n_control is None or stored.get("n_control") == n_control


def write_seed(cell: Path, seed: int, result: dict, frames: dict[str, pd.DataFrame]) -> Path:
    """Write one seed's folder completely, then put it in place."""
    final = cell / f"seed_{seed}"
    tmp = cell / f"seed_{seed}.partial-{socket.gethostname()}-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    (tmp / "metrics.json").write_text(json.dumps(result, indent=1))
    for mode, frame in frames.items():
        frame.to_parquet(tmp / f"per_recording_{mode}.parquet", index=False)
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    return final


def current_results(cell: Path, expected: dict[int, dict]) -> list[dict]:
    """Stored results of the seeds in ``expected`` whose inputs are still the current ones."""
    out = []
    for seed in sorted(expected):
        stored = read_seed(cell, seed)
        if stored is not None and stored.get("fingerprint") == expected[seed]:
            out.append(stored)
    return out


def _write_json(path: Path, value: dict) -> None:
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}-{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1))
    os.replace(tmp, path)  # readers see the old file or the new one, never half of it


def write_summary(cell: Path, expected: dict[int, dict]) -> dict:
    """Per mode: mean and std (``ddof=1``) over the seeds whose stored result matches the current inputs.

    Results left from earlier inputs (an older benchmark file, a refitted map) are left out, so the summary never
    mixes two versions. A mode or a control that only some seeds have is summarised over those seeds.
    """
    results = current_results(cell, expected)
    if not results:
        raise ValueError(f"{cell}: no stored result matches the current inputs")
    summary = {"projection": results[0]["projection"], "benchmark": results[0]["benchmark"],
               "seeds": [r["seed"] for r in results], "written": now(), "modes": {}}
    modes = list(dict.fromkeys(mode for r in results for mode in r["modes"]))
    for mode in modes:
        blocks = [r["modes"][mode] for r in results if mode in r["modes"]]
        first = blocks[0]
        entry = {key: first[key] for key in ("chance_top1", "chance_top5", "n_scored", "n_recordings", "n_classes",
                                             "in_fit_share")}
        entry["n_seeds"] = len(blocks)
        for key in ("top1", "top5", "window_top1"):
            values = np.array([b[key] for b in blocks if b.get(key) is not None], dtype=float)
            if len(values):
                entry[key] = {"mean": float(values.mean()),
                              "std": float(values.std(ddof=1)) if len(values) > 1 else None,
                              "per_seed": values.tolist()}
        controls = [b["control"] for b in blocks if "control" in b]
        if controls:
            entry["control_top1"] = float(np.mean([c["top1_mean"] for c in controls]))
            entry["control_top1_std"] = float(np.mean([c["top1_std"] for c in controls]))
            entry["p_top1_per_seed"] = [c["p_top1"] for c in controls]
        summary["modes"][mode] = entry
    _write_json(cell / "summary.json", summary)
    return summary


def read_summary(cell: Path) -> dict | None:
    try:
        return json.loads((cell / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None


# ------------------------------------------------------------------ claims
def _claim_file(path: Path) -> tuple[dict | None, bool]:
    """``(claim, fresh)``: the claim in ``path`` (None if unreadable) and whether the file is younger than
    ``CLAIM_HOURS``. A missing file is ``(None, False)``."""
    try:
        fresh = time.time() - path.stat().st_mtime <= CLAIM_HOURS * 3600
        text = path.read_text()
    except OSError:
        return None, False
    try:
        return json.loads(text), fresh
    except json.JSONDecodeError:
        return None, fresh


def read_claim(cell: Path) -> dict | None:
    """The claim on a cell, or None when there is none or it is older than ``CLAIM_HOURS``."""
    held, fresh = _claim_file(cell / "claim.json")
    return held if fresh else None


def claim(cell: Path, agent: str, note: str = "") -> dict | None:
    """Claim a cell for ``agent``. Returns None on success, or the claim of the agent that holds it.

    The claim is written to a private file and hard-linked into place, so it appears complete or not at all and
    only one of several agents can create it. A claim is taken over only if it is this agent's own or stale; it is
    moved aside first and put back if it turns out another agent made it in the meantime.
    """
    cell.mkdir(parents=True, exist_ok=True)
    path = cell / "claim.json"
    mine = f"{socket.gethostname()}-{os.getpid()}"
    tmp, aside = cell / f".claim.{mine}.tmp", cell / f".claim.{mine}.aside"
    tmp.write_text(json.dumps({"agent": agent, "host": socket.gethostname(), "pid": os.getpid(), "since": now(),
                               "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "note": note}, indent=1))

    def other(held: dict | None, fresh: bool) -> bool:  # a fresh claim that is not ours
        return fresh and (held is None or held.get("agent") != agent)

    try:
        for _ in range(3):
            try:
                os.link(tmp, path)
                return None
            except FileExistsError:
                pass
            held, fresh = _claim_file(path)
            if other(held, fresh):
                return held or {"agent": "unknown"}
            try:
                os.rename(path, aside)  # our own claim or a stale one: take it out of the way
            except FileNotFoundError:
                continue
            held, fresh = _claim_file(aside)
            if other(held, fresh):  # another agent claimed between the look and the move: give it back
                try:
                    os.link(aside, path)
                except FileExistsError:
                    pass
                aside.unlink(missing_ok=True)
                return held or {"agent": "unknown"}
            aside.unlink(missing_ok=True)
        return read_claim(cell) or {"agent": "unknown"}
    finally:
        tmp.unlink(missing_ok=True)


def release(cell: Path, agent: str) -> bool:
    """Remove the claim if ``agent`` holds it (or it is stale)."""
    held, fresh = _claim_file(cell / "claim.json")
    if fresh and (held is None or held.get("agent") != agent):
        return False
    (cell / "claim.json").unlink(missing_ok=True)
    return True
