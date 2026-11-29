"""One alignment config (PRD section 7), parsed and validated. No torch import here, so ``--dry-run`` stays light.

    a:
      modality: audio
      model: birdmae_large
      layer: default            # int, default or last
      sources:
        - {dataset: zebra_finch, unit: whole}
    b: {...}                    # same fields
    method: geowarp             # optional, the only method so far
    params: {}                  # optional, any of GEOWARP_DEFAULTS
    seeds: paper                # optional: paper, one int, or a list of ints
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from alignment_pipeline.features import FeatureSource, ResolvedSource, resolve_side
from alignment_pipeline.naming import alignment_name

DEFAULT_METHOD = "geowarp"
METHODS = ("geowarp",)
# The paper's hyperparameters (Sec. B "General setup"). num_clusters is capped at min(n_A, n_B, batch_size) during the
# fit (effective_num_clusters), so 12 texts give 12 clusters (pipeline/alignment/AGENTS.md, A2).
GEOWARP_DEFAULTS = {"num_clusters": 30, "num_restarts": 30, "batch_size": 10_000, "num_iterations": 100}
PARAM_MINIMUM = {"num_clusters": 2, "num_restarts": 1, "batch_size": 2, "num_iterations": 0}
# unpaired_rosetta.randomness.SEEDS = derive_seeds(42, 5); copied so that parsing needs no torch (a test checks it)
PAPER_SEEDS = (734796314, 576165995, 2197670066, 839703249, 2584932063)
SEED_LIMIT = 2**32  # numpy.random.RandomState, used by the k-means seeds, needs seeds below 2**32
TOP_LEVEL_KEYS = {"a", "b", "method", "params", "seeds"}
SIDE_KEYS = {"modality", "model", "layer", "sources"}
SOURCE_KEYS = {"dataset", "unit"}


@dataclass(frozen=True)
class SideConfig:
    modality: str
    model: str
    layer: int | str
    sources: tuple[FeatureSource, ...]

    def resolve(self, root: Path | None = None) -> list[ResolvedSource]:
        return resolve_side(list(self.sources), root)


@dataclass(frozen=True)
class AlignmentConfig:
    a: SideConfig
    b: SideConfig
    method: str = DEFAULT_METHOD
    params: dict = field(default_factory=lambda: dict(GEOWARP_DEFAULTS))  # merged with the defaults
    seeds: tuple[int, ...] = PAPER_SEEDS


def _check_keys(where: str, value, allowed: set[str], required: set[str]) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping, got {type(value).__name__}")
    unknown = set(value) - allowed
    if unknown:
        hint = " (the alignment name is derived from the inputs, it is not configured)" if "name" in unknown else ""
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}{hint}; allowed: {sorted(allowed)}")
    missing = required - set(value)
    if missing:
        raise ValueError(f"{where}: missing keys {sorted(missing)}")


def parse_side(where: str, raw) -> SideConfig:
    _check_keys(where, raw, SIDE_KEYS, {"modality", "model", "sources"})
    sources_raw = raw["sources"]
    if not isinstance(sources_raw, list) or not sources_raw:
        raise ValueError(f"{where}.sources must be a non-empty list")
    layer = raw.get("layer", "default")
    sources = []
    for i, s in enumerate(sources_raw):
        _check_keys(f"{where}.sources[{i}]", s, SOURCE_KEYS, SOURCE_KEYS)
        sources.append(FeatureSource(raw["modality"], s["dataset"], s["unit"], raw["model"], layer))
    return SideConfig(raw["modality"], raw["model"], sources[0].layer, tuple(sources))


def parse_params(method: str, raw) -> dict:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"params must be a mapping, got {type(raw).__name__}")
    unknown = set(raw) - set(GEOWARP_DEFAULTS)
    if unknown:
        raise ValueError(f"params: unknown {sorted(unknown)} for method {method!r}; allowed: {sorted(GEOWARP_DEFAULTS)}")
    params = dict(GEOWARP_DEFAULTS)
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < PARAM_MINIMUM[key]:
            raise ValueError(f"params.{key} must be an integer >= {PARAM_MINIMUM[key]}, got {value!r}")
        params[key] = int(value)
    return params


def effective_num_clusters(params: dict, n_a: int, n_b: int) -> tuple[int, str | None]:
    """The cluster count ``C`` the fit uses, and why it is lower than ``params["num_clusters"]`` (None if it is not).

    Upstream uses one ``C`` for both sides (the QAP matches ``C`` centres of A to ``C`` centres of B) and runs k-means
    on at most ``batch_size`` rows per side, so ``C <= min(n_A, n_B, batch_size)``.
    """
    requested = int(params["num_clusters"])
    limits = {f"side A has {n_a} rows": n_a, f"side B has {n_b} rows": n_b,
              f"batch_size is {params['batch_size']}": int(params["batch_size"])}
    used = min(requested, *limits.values())
    if used == requested:
        return used, None
    return used, f"num_clusters {requested} capped to {used}: {min(limits, key=limits.get)}"


# One MPOpt solve (the cluster matching of one restart) measured on atcremers E5-2697 v4 nodes, 10 000-row batches
# (runs/2026-11-28_profile-clusters). Its work grows with the edges of the matching graph, C^2 (C-1)^2 / 2, and the time
# per edge grows with C as well (0.1-0.26 ms at 30, 0.15 ms at 50, 0.36 ms at 75), so estimates scale from the
# nearest measured C and are rough beyond it.
QAP_SECONDS_MEASURED = {30: (40.0, 98.0), 50: (442.0, 442.0), 75: (5493.0, 5493.0)}  # C: (fastest, slowest) restart


def matching_edges(clusters: int) -> int:
    return (clusters * (clusters - 1)) ** 2 // 2


def qap_seconds_estimate(clusters: int) -> tuple[float, float]:
    """Rough (low, high) seconds of one cluster matching, scaled by edges from the nearest measured C."""
    base = min(QAP_SECONDS_MEASURED, key=lambda c: abs(c - clusters))
    scale = matching_edges(clusters) / matching_edges(base)
    low, high = QAP_SECONDS_MEASURED[base]
    return low * scale, high * scale


def parse_seeds(raw) -> tuple[int, ...]:
    if raw is None or raw == "paper":
        return PAPER_SEEDS
    values = raw if isinstance(raw, list) else [raw]
    if not values:
        raise ValueError("seeds must not be empty")
    for v in values:
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < SEED_LIMIT:
            raise ValueError(f"seeds must be 'paper' or integers in [0, 2**32), got {v!r}")
    if len(set(values)) != len(values):
        raise ValueError(f"seeds contain duplicates: {values}")
    return tuple(int(v) for v in values)


def parse_config(raw) -> AlignmentConfig:
    _check_keys("config", raw, TOP_LEVEL_KEYS, {"a", "b"})
    method = raw.get("method", DEFAULT_METHOD)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    config = AlignmentConfig(
        parse_side("a", raw["a"]), parse_side("b", raw["b"]), method,
        parse_params(method, raw.get("params")), parse_seeds(raw.get("seeds")),
    )
    return config


def load_config(path: Path) -> tuple[AlignmentConfig, str]:
    """The parsed config and the file's text (kept for the run record)."""
    import yaml

    text = Path(path).read_text()
    return parse_config(yaml.safe_load(text)), text


def name_of(config: AlignmentConfig, resolved_a: list[ResolvedSource], resolved_b: list[ResolvedSource]) -> str:
    def side(resolved):
        return (resolved[0].source.model, resolved[0].layer, [(r.source.dataset, r.source.unit) for r in resolved])

    return alignment_name(side(resolved_a), side(resolved_b), config.method, config.params,
                          DEFAULT_METHOD, GEOWARP_DEFAULTS)


def fingerprint(config: AlignmentConfig, resolved_a, resolved_b, seed: int) -> dict:
    """What a stored alignment was fitted from. Compared on reruns before a finished folder is skipped."""
    return {
        "method": config.method,
        "params": dict(config.params),
        "seed": int(seed),
        "a": [r.identity() for r in resolved_a],
        "b": [r.identity() for r in resolved_b],
    }
