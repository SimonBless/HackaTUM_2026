"""The state of one cell of the table projection x benchmark (PRD section 8).

    done         every finished seed of the projection is scored, from the inputs as they are now
    claimed      an agent holds the cell
    ready        every needed embedding exists: it can be scored now
    embedding    a needed embedding is being written
    todo         a needed embedding is missing
    unsupported  this version cannot score the projection (e.g. audio -> audio), or the benchmark's data is absent
"""

from __future__ import annotations

from validation_pipeline import output, scoring, store
from validation_pipeline.benchmark import Benchmark
from validation_pipeline.projection import finished_seeds, model_pair

DONE, CLAIMED, READY, EMBEDDING, TODO, UNSUPPORTED = "done", "claimed", "ready", "embedding", "todo", "unsupported"


def cell_status(projection: str, benchmark: Benchmark) -> dict:
    out = {"projection": projection, "benchmark": benchmark.name, "detail": "", "missing": []}
    try:
        pair = model_pair(projection)
        classes = scoring.benchmark_recordings(benchmark).classes
    except (ValueError, FileNotFoundError) as error:
        return {**out, "state": UNSUPPORTED, "detail": str(error)}
    req = scoring.requirements(pair, benchmark)
    checks = scoring.check(req, benchmark, classes, pair.name)
    out["checks"] = checks
    out["missing"] = [c.entry.label() for c in checks if c.state != store.READY]
    cell = output.cell_dir(pair.name, benchmark.name)
    summary = output.read_summary(cell)
    seeds = finished_seeds(projection)
    if summary is not None and seeds and all(c.state == store.READY for c in checks):
        # done only while every seed's stored result was made from the current map, benchmark file and embeddings
        entries = {c.entry.label(): store.created(c.entry) for c in checks}
        expected = output.expected_fingerprints(projection, seeds, benchmark.sha256, entries)
        if len(output.current_results(cell, expected)) == len(seeds) and set(seeds) <= set(summary["seeds"]):
            return {**out, "state": DONE, "summary": summary}
    held = output.read_claim(cell)
    if held is not None:
        return {**out, "state": CLAIMED, "detail": f"{held.get('agent')} since {held.get('since')}"}
    states = {c.state for c in checks}
    if states == {store.READY}:
        return {**out, "state": READY}
    return {**out, "state": EMBEDDING if store.MISSING not in states else TODO,
            "detail": "needs " + ", ".join(out["missing"])}
