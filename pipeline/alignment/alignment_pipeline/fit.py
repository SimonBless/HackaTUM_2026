"""One GeoWarP fit (PRD section 4): optional PCA of side A, then ``unpaired_rosetta.WassersteinProcrustes``.

Inputs are the concatenated, L2-normalised sides from ``features.load_side``. The aligner itself subtracts each
side's mean and normalises again.

Reproducibility: the PCA runs in torch on upstream's fixed thread count (``unpaired_rosetta.determinism``) with the
CPU kernels upstream pins (MKL/ATen AVX2, set when ``unpaired_rosetta`` is imported before torch). In NumPy it would
run on OpenBLAS with the environment's thread count, and the last bits of the basis would change with ``--cpus``;
the discrete matching of the fit then amplifies them into a different map.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import unpaired_rosetta  # noqa: F401  first: pins MKL/ATen to AVX2 before torch is imported, as upstream intends
import numpy as np
import torch
from unpaired_rosetta import WassersteinProcrustes
from unpaired_rosetta.determinism import torch_threads

from alignment_pipeline.config import effective_num_clusters
from alignment_pipeline.transform import Alignment

EIGEN_TOLERANCE = 1e-10  # relative to the largest eigenvalue: smaller directions count as zero variance


@torch.inference_mode()
def pca_projection(x: np.ndarray, dim: int, chunk_rows: int = 65_536) -> tuple[np.ndarray, np.ndarray]:
    """Mean ``[d]`` and the leading principal axes ``[k, d]`` of ``x``, ``k = min(dim, rank)``.

    Computed from the float64 covariance in chunks (memory O(d^2)), so it works for large n. The sign of every axis
    is fixed (largest absolute entry positive), so the result does not depend on the eigen solver's sign choice.
    """
    n, d = x.shape
    with torch_threads():
        xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        mean = xt.double().mean(dim=0)
        cov = torch.zeros((d, d), dtype=torch.float64)
        for start in range(0, n, chunk_rows):
            block = xt[start : start + chunk_rows].double() - mean
            cov += block.T @ block
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)  # ascending
    eigenvalues, eigenvectors = eigenvalues.flip(0).numpy(), eigenvectors.flip(1).numpy()
    if eigenvalues[0] <= 0:
        raise ValueError("side A has no variance (all rows are identical), so no PCA basis exists")
    rank = int((eigenvalues > EIGEN_TOLERANCE * eigenvalues[0]).sum())
    components = eigenvectors[:, : min(dim, rank)].T
    signs = np.sign(components[np.arange(len(components)), np.abs(components).argmax(axis=1)])
    components = components * signs[:, None]
    return mean.numpy().astype(np.float32), np.ascontiguousarray(components, dtype=np.float32)


@torch.inference_mode()
def project(x: np.ndarray, mean: np.ndarray, components: np.ndarray, chunk_rows: int = 65_536) -> np.ndarray:
    """``(x - mean) @ components.T`` in float32, chunked, in torch on the fixed thread count (see module docstring)."""
    out = np.empty((x.shape[0], components.shape[0]), dtype=np.float32)
    m, c = torch.from_numpy(mean), torch.from_numpy(components)
    with torch_threads():
        for start in range(0, x.shape[0], chunk_rows):
            block = torch.from_numpy(np.ascontiguousarray(x[start : start + chunk_rows], dtype=np.float32))
            out[start : start + len(block)] = ((block - m) @ c.T).numpy()
    return out


@dataclass
class PreparedA:
    """Side A as the aligner sees it: projected by PCA if ``d_A > d_B``, else unchanged. Shared by all seeds."""

    x_fit: np.ndarray
    proj_mean: np.ndarray | None
    proj_components: np.ndarray | None
    seconds: float = 0.0  # time of the PCA and projection (not part of fit_seconds)


def prepare_a(x: np.ndarray, d_b: int) -> PreparedA:
    """The map is semi-orthogonal, ``W in St(d_A, d_B)``, which needs ``d_A <= d_B``: reduce A by PCA if wider."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.shape[1] <= d_b:
        return PreparedA(x, None, None)
    started = time.perf_counter()
    mean, components = pca_projection(x, d_b)
    x_fit = project(x, mean, components)
    return PreparedA(x_fit, mean, components, round(time.perf_counter() - started, 3))


@dataclass
class FitResult:
    alignment: Alignment
    aligner: WassersteinProcrustes  # kept so tests can compare the stored map with the aligner's own transform
    info: dict


def fit_geowarp(x: np.ndarray, y: np.ndarray, params: dict, seed: int, num_workers: int = 1,
                verbose: bool = False, prepared: PreparedA | None = None) -> FitResult:
    """Fit A -> B. ``x [n, d_A]`` and ``y [m, d_B]`` are unordered, unpaired, L2-normalised float32 sets.

    ``prepared`` (from ``prepare_a(x, d_B)``) skips recomputing the PCA when several seeds share the same data.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float32)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(f"expected two 2-D arrays, got {x.shape} and {y.shape}")
    n, d_a = x.shape
    m, d_b = y.shape
    if min(n, m) < 2:
        raise ValueError(f"both sides need at least 2 rows, got {n} and {m}")
    if prepared is None:
        prepared = prepare_a(x, d_b)
    elif prepared.x_fit.shape[0] != n or (prepared.proj_mean is None) != (d_a <= d_b):
        raise ValueError("prepared side A does not belong to these inputs")
    x_fit = prepared.x_fit
    started = time.perf_counter()
    num_clusters, cluster_cap = effective_num_clusters(params, n, m)
    aligner = WassersteinProcrustes(
        num_clusters=num_clusters,
        num_restarts=int(params["num_restarts"]),
        batch_size=int(params["batch_size"]),
        num_iterations=int(params["num_iterations"]),
        num_workers=int(num_workers),
        verbose=verbose,
    )
    aligner.fit(torch.from_numpy(x_fit), torch.from_numpy(y), randomness=int(seed))
    alignment = Alignment(
        aligner.weight.numpy(), aligner.mean_x.numpy()[0], aligner.mean_y.numpy()[0],
        prepared.proj_mean, prepared.proj_components,
    )
    d_mapped = int(x_fit.shape[1])
    warnings = []
    # every Procrustes step uses at most min(n, m, batch_size) pseudo-pairs; with fewer pairs than dimensions the
    # rest of W is the SVD's arbitrary completion of the null space
    pairs_per_step = min(n, m, int(params["batch_size"]))
    if pairs_per_step < d_mapped:
        warnings.append(f"underdetermined: each Procrustes step uses at most {pairs_per_step} pseudo-pairs for a "
                        f"{d_mapped} x {d_b} map, so most of W is arbitrary")
    if cluster_cap:
        warnings.append(cluster_cap)
    info = {
        "n_a": n, "n_b": m, "d_a": d_a, "d_b": d_b, "d_a_mapped": d_mapped,
        "projection_applied": prepared.proj_mean is not None,
        "effective_num_clusters": num_clusters,
        "pairs_per_step": pairs_per_step,
        "warnings": warnings,
        "fit_seconds": round(time.perf_counter() - started, 3),  # the aligner only
        "pca_seconds": prepared.seconds,  # shared by all seeds of a run
    }
    return FitResult(alignment, aligner, info)
