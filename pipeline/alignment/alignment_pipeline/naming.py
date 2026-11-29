"""The alignment name, derived from the inputs (PRD section 5.1)::

    <name>    = <side A>__<side B>[__<method>-<hash>]
    <side>    = <model>.L<layer>.<sources>
    <sources> = <dataset>-<unit>+<dataset>-<unit>+...      sorted by (dataset, unit)

The suffix appears only when the method or its hyperparameters differ from the paper defaults. A side whose source
list is longer than ``MAX_SOURCES_CHARS`` is written ``<count>src-<hash>``.
"""

from __future__ import annotations

import hashlib
import json

MAX_SOURCES_CHARS = 80
MAX_NAME_CHARS = 200  # the run record folder adds 11 characters; one path component may have at most 255 bytes
HASH_CHARS = 8


def short_hash(value) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(text.encode()).hexdigest()[:HASH_CHARS]


def sources_part(pairs: list[tuple[str, str]]) -> str:
    """``pairs`` = [(dataset, unit), ...] in any order."""
    ordered = sorted(pairs)
    text = "+".join(f"{dataset}-{unit}" for dataset, unit in ordered)
    if len(text) > MAX_SOURCES_CHARS:
        return f"{len(ordered)}src-{short_hash([list(p) for p in ordered])}"
    return text


def side_part(model: str, layer: int, pairs: list[tuple[str, str]]) -> str:
    return f"{model}.L{int(layer):02d}.{sources_part(pairs)}"


def alignment_name(
    side_a: tuple[str, int, list[tuple[str, str]]],
    side_b: tuple[str, int, list[tuple[str, str]]],
    method: str,
    params: dict,
    default_method: str,
    default_params: dict,
) -> str:
    """``side_*`` = (model, resolved layer, [(dataset, unit), ...]). ``params`` are the full, merged hyperparameters."""
    name = f"{side_part(*side_a)}__{side_part(*side_b)}"
    if method != default_method or params != default_params:
        name += f"__{method}-{short_hash({'method': method, 'params': params})}"
    if len(name) > MAX_NAME_CHARS:
        raise ValueError(f"alignment name has {len(name)} characters (limit {MAX_NAME_CHARS}): {name}")
    return name
