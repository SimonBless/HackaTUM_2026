#!/usr/bin/env python
"""Embed the class names of a benchmark with the text model of a projection (PRD section 5). Needs a GPU.

    PYTHONPATH=src PYTHONNOUSERSITE=1 <text env>/bin/python -s -P pipeline/validation/scripts/embed_classes.py \
        --projection <name> --benchmark <name> [<name> ...]

The only texts this script reads or embeds are the benchmark's class names, exactly as written. From the projection
folder it takes one thing: which text model to use (``projection.json``: model name, encoder, checkpoint, pooling).
It never opens a text list or a text embedding of the training side. The encoder code is the shared
``hackatum.encoders.text``. Every layer is stored, so every projection with this text model can use the result:

    <HK_VALIDATION>/_classes/<benchmark>/<model>/{texts.parquet, layer_<kk>.npy, meta.json}
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

STAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_DIR))

from validation_pipeline import scoring, store  # noqa: E402
from validation_pipeline.benchmark import load_benchmark  # noqa: E402
from validation_pipeline.projection import model_pair, text_model_spec  # noqa: E402


def load_encoder(spec: dict, device: str):
    """The text encoder a projection names, from the shared ``hackatum.encoders.text``."""
    try:  # the general text stage rebuilds any stored text model (any Hub repo, CLAP text, word vectors) from its meta
        from hackatum.encoders.text import models as text_models
    except ImportError:
        text_models = None  # older text stage: only the mean-pooled language models below
    if text_models is not None:
        encoder = text_models.from_meta(spec, device=device)
        encoder.embed_classes = encoder.embed  # honours the stored pooling; one array per layer
        return encoder
    name = spec.get("encoder")
    if not str(spec.get("pooling", "")).startswith("mean over"):
        raise SystemExit(f"text encoder {name!r}: only mean pooling is supported here "
                         f"(the projection says: {spec.get('pooling')!r})")
    if spec.get("hf_repo"):  # Hub weights (root AGENTS.md D1: HF_HUB_CACHE, HF_HUB_OFFLINE)
        from hackatum.encoders.text import hf_llm
        return hf_llm.load(name, device=device)
    from hackatum.encoders.text import qwen3_llm
    if name not in qwen3_llm.CHECKPOINTS:
        raise SystemExit(f"text encoder {name!r} is neither a Hub model nor a known local checkpoint")
    return qwen3_llm.load(name, device=device)


def run_name(text_model: str) -> str:
    """The run folder of a class-name embedding: ``runs/<date>_embed-classes_<text model>/`` (logs in ``logs/``)."""
    return f"{dt.date.today().isoformat()}_embed-classes_{text_model}"


def embed_layers(encoder, classes: list[str], batch_size: int) -> list[np.ndarray]:
    """One ``[n_classes, dim_k]`` array per layer. Layers may differ in width (CLAP: 768-d blocks, 512-d projection)."""
    embed = getattr(encoder, "embed_classes", None) or encoder.embed_mean  # older text stage: mean pooling only
    return [np.asarray(layer) for layer in embed(classes, batch_size=batch_size)]


def write_entry(tmp: Path, final: Path, x: list[np.ndarray], classes: list[str], meta: dict) -> None:
    pd.DataFrame({"row": range(len(classes)), "text": classes}).to_parquet(tmp / "texts.parquet", index=False)
    for k, layer in enumerate(x):
        np.save(tmp / f"layer_{k:02d}.npy", layer.astype(np.float16))
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(STAGE_DIR), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--projection", required=True)
    parser.add_argument("--benchmark", required=True, nargs="+", help="one or more; the model is loaded once")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="embed again even if the entry exists")
    args = parser.parse_args(argv)
    os.umask(0o002)

    pair = model_pair(args.projection)
    todo = []
    for name in args.benchmark:
        benchmark = load_benchmark(name)
        classes = scoring.benchmark_recordings(benchmark).classes
        req = scoring.requirements(pair, benchmark)
        if scoring.check(req, benchmark, classes, pair.name)[-1].state == store.READY and not args.force:
            print(f"{req.text.label()}: already there ({req.text.model_dir})")
        else:
            todo.append((benchmark, classes, req.text))
    if not todo:
        return 0

    spec = text_model_spec(args.projection)
    started = time.time()
    encoder = load_encoder(spec, args.device)
    print(f"{spec.get('encoder')}: loaded in {time.time() - started:.0f} s", flush=True)
    gpu = ""
    if args.device.startswith("cuda"):
        import torch
        gpu = torch.cuda.get_device_name()

    written = []
    for benchmark, classes, entry in todo:
        x = embed_layers(encoder, classes, args.batch_size)  # one [n_classes, dim_k] array per layer
        bad = [k for k, layer in enumerate(x) if layer.ndim != 2 or layer.shape[0] != len(classes)
               or not np.isfinite(layer).all()]
        if bad:
            raise SystemExit(f"{benchmark.name}: embedding failed in layers {bad} (wrong shape or not finite)")
        if not 0 <= pair.text_layer < len(x):
            raise SystemExit(f"the projection uses text layer {pair.text_layer}, the encoder returns {len(x)} layers")
        final = entry.model_dir
        tmp = final.with_name(f".{entry.model}.tmp-{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            write_entry(tmp, final, x, classes, {
            "benchmark": benchmark.name, "benchmark_sha256": benchmark.sha256, "dataset": benchmark.dataset,
            "labelled_by": benchmark.labelled_by, "n_texts": len(classes), "model": entry.model, **spec,
            "batch_size": args.batch_size, "layers": list(range(len(x))),
            "dims": {str(k): int(layer.shape[1]) for k, layer in enumerate(x)}, "dim": int(x[pair.text_layer].shape[1]),
            "dtype": "float16", "normalised": False, "text_model_from_projection": pair.name, "gpu": gpu,
            "slurm_job": os.environ.get("SLURM_JOB_ID", ""), "git_commit": git_commit(),
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            })
        except BaseException:  # a half-written folder must not look like an embedding in progress
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        written.append(str(final))
        print(f"{benchmark.name}: {len(classes)} class names, {len(x)} layers, dim {x[pair.text_layer].shape[1]} "
              f"(layer {pair.text_layer}) -> {final}", flush=True)

    runs = Path(os.environ.get("HK_VALIDATION_RUNS", STAGE_DIR / "runs"))  # run record (root AGENTS.md D3)
    run = runs / run_name(pair.text_model)
    run.mkdir(parents=True, exist_ok=True)
    with (run / "run.jsonl").open("a") as f:  # one line per invocation
        f.write(json.dumps({"command": shlex.join([sys.executable, *sys.argv]), "git_commit": git_commit(),
                            "finished": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                            "projection": pair.name, "text_model": pair.text_model,
                            "benchmarks": [b.name for b, _, _ in todo], "outputs": written, "gpu": gpu,
                            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "state": "done"}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
