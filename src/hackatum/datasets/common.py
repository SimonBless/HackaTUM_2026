"""Helpers shared by the dataset builders (audio writing, splits, permissions)."""

import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SEED = 0
HELDOUT_FRAC = 0.2


def to_mono(x: np.ndarray, channel: int | None = None) -> np.ndarray:
    """(frames,) or (frames, channels) -> (frames,). channel=None averages channels."""
    if x.ndim == 1:
        return x
    if channel is not None:
        return x[:, channel]
    return x.mean(axis=1)


def write_wav(path: Path, audio: np.ndarray, sr: int, subtype: str = "PCM_16") -> float:
    """Write a mono WAV (group-writable) and return its duration in seconds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, audio, sr, subtype=subtype)
    os.replace(tmp, path)
    _group_writable(path)
    return len(audio) / sr


def _group_writable(path: Path) -> None:
    try:
        mode = os.stat(path).st_mode
        os.chmod(path, mode | stat.S_IRGRP | stat.S_IWGRP)
    except OSError:
        pass


def make_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, os.stat(path).st_mode | stat.S_IRWXG)
    except OSError:
        pass
    return path


def grouped_stratified_split(
    labels: pd.Series,
    groups: pd.Series | None = None,
    heldout_frac: float = HELDOUT_FRAC,
    seed: int = SEED,
) -> pd.Series:
    """Return a Series of "fit"/"heldout", stratified by `labels`.

    Within each class, whole groups (e.g. the source recording) are assigned to one split so near-duplicate
    clips never straddle fit/heldout. Groups are taken in a seeded random order until the class reaches
    ~heldout_frac of its clips. A group spanning several classes is assigned by its first class seen.
    """
    labels = labels.astype(str).reset_index(drop=True)
    groups = (pd.Series(np.arange(len(labels))) if groups is None else groups.astype(str)).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    split = pd.Series("fit", index=labels.index, dtype=object)
    assigned: dict[str, str] = {}
    for cls in sorted(labels.unique()):
        idx = labels.index[labels == cls]
        target = int(round(heldout_frac * len(idx)))
        n_held = sum(1 for g in groups[idx] if assigned.get(g) == "heldout")
        cls_groups = [g for g in pd.unique(groups[idx]) if g not in assigned]
        sizes = groups[idx].value_counts()
        for g in rng.permutation(np.array(cls_groups, dtype=object)):
            if n_held < target and n_held + sizes[g] <= max(target, 1) + sizes[g] // 2:
                assigned[g] = "heldout"
                n_held += sizes[g]
            else:
                assigned[g] = "fit"
    split[:] = groups.map(assigned).to_numpy()
    return split


def group_disjoint_split(
    labels: pd.Series,
    groups: pd.Series,
    heldout_frac: float = HELDOUT_FRAC,
    seed: int = SEED,
    n_trials: int = 200,
) -> pd.Series:
    """Return "fit"/"heldout" with every group (e.g. a bird) entirely in one split, roughly stratified by label.

    Groups usually carry several labels, so exact stratification is impossible. Procedure (deterministic for a
    seed): in each of `n_trials` trials, visit the groups in a seeded random order and move a group to heldout
    whenever that lowers the cost sum_c |heldout_c / n_c - heldout_frac| (per-class held-out share, plus the same
    term for the overall share); two passes per trial. The lowest-cost trial wins.
    """
    labels = labels.astype(str).reset_index(drop=True)
    groups = groups.astype(str).reset_index(drop=True)
    counts = pd.crosstab(groups, labels)  # groups x classes
    names, mat = counts.index.to_numpy(), counts.to_numpy(dtype=float)
    mat = np.hstack([mat, mat.sum(axis=1, keepdims=True)])  # last column = overall share
    tot = mat.sum(axis=0)

    def cost(held):
        return np.abs(held / tot - heldout_frac).sum()

    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    for _ in range(n_trials):
        sel = np.zeros(len(names), dtype=bool)
        held = np.zeros(mat.shape[1])
        cur = cost(held)
        order = rng.permutation(len(names))
        for _pass in range(2):
            for i in order:
                new = held - mat[i] if sel[i] else held + mat[i]
                c = cost(new)
                if c < cur - 1e-12:
                    sel[i], held, cur = not sel[i], new, c
        if cur < best_cost:
            best, best_cost = sel.copy(), cur
    assigned = dict(zip(names, np.where(best, "heldout", "fit")))
    return groups.map(assigned)


def summarize(df: pd.DataFrame, level: str = "call_type") -> str:
    """Counts per class x split as a printable table."""
    t = df.assign(_l=df[level].replace("", "<none>")).groupby(["_l", "split"]).size().unstack(fill_value=0)
    t.index.name = level
    t["total"] = t.sum(axis=1)
    return t.to_string()
