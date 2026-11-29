"""Embed the bag-of-words lists of each dataset with a text encoder and store ALL layers under ~/embeddings/text.

Same structure as ~/embeddings/audio (layout: src/hackatum/cache.py, TEXT_LAYERS):

    text/<dataset>/<list>/<model>/layer_XX.npy    (audio: audio/<dataset>/<window>/<model>/layer_XX.npy)

Each dataset has its own bag-of-words folder configs/bag_of_words/<dataset>/ with the lists labels, words_20,
words_30, words_40, words_50, words_100 (nested; see its README.md); texts.parquet records the species the folder
covers (DATASETS below). One output folder per (dataset, list, model); only the requested models are
written, atomically, and existing folders are skipped unless --force.

    PY=$CONDA_BASE/envs/hk-text/bin/python      # LRZ: slurm/embed_text_hf.sh sets paths, HF cache and env
    $PY -I pipeline/preprocessing/scripts/embed_text_layers.py --datasets meerkat      # labels, qwen3_8b_mean
    $PY -I pipeline/preprocessing/scripts/embed_text_layers.py --catalog              # rebuild catalog.parquet only

Models (encoder + pooling). All `*_mean` models load from the Hugging Face Hub (src/hackatum/encoders/text/hf_llm.py,
pinned commit in meta.json) and use the mean over the tokens of the bare text (no prompt, no chat template) with one
attention-sink token in front that is not pooled:
    qwen3_8b_mean     Qwen/Qwen3-8B              [default]
    qwen3_32b_mean    Qwen/Qwen3-32B
    gemma3_27b_mean   google/gemma-3-27b-pt      (gated)
    llama_13b_mean    huggyllama/llama-13b
    qwen3_8b_gen      Qwen3-8B from ~/models (qwen3_llm.py), generative token pooling   [not used yet]
Paper-faithful Qwen3-8B poolings (src/hackatum/encoders/text/qwen3_paper.py, Schnaus et al. 2026), Hub weights:
    qwen3_8b_paper_gen   generative token pooling, greedy, 128 tokens, prompt "Imagine what it would sound like
                         to hear: {}" (the paper's image prompt adapted to audio)
    qwen3_8b_paper_mean  the paper's qwen3-8b-mean: chat template, mean over all tokens

Lists (= the <list> folder): a bag-of-words list configs/bag_of_words/<dataset>/<list>.yaml (labels, words_N, eval),
or a text set of src/hackatum/text_sets.py (descriptions_v1, templates_v1, llm_rich_v3, ...; needs the dataset in
configs/class_names.yaml), or `captions` (per-clip captions of a captioning corpus, see CAPTION_SOURCES). Bag-of-words
lists win when both exist. Pairs (dataset, list) without a source are skipped.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# this checkout's src/ first: with a shared env whose `hackatum` is installed editable from another checkout, the code of
# the checkout this script lives in must win
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3] / "src"))


import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from hackatum import cache, text_sets
from hackatum.paths import MODELS, REPO_ROOT, TEXT_LAYERS

BOW = REPO_ROOT / "configs" / "bag_of_words"
BOW_LISTS = ("labels", "words_20", "words_30", "words_40", "words_50", "words_100", "eval")  # eval: optional
LISTS = BOW_LISTS + text_sets.TEXT_SETS + ("captions",)


def clotho_captions():
    """Clotho v2.1: 5 captions per clip; item_id = the clip's webdataset key (hackatum.datasets.clotho.keys)."""
    from hackatum.datasets import clotho as C
    keys = C.keys()
    rows, sources = [], []
    for split in C.SPLITS:
        f = C.RAW / f"clotho_captions_{split}.csv"
        sources.append({"source": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
        for r in C.captions(split).itertuples(index=False):
            for i in range(1, 6):
                rows.append((keys[(split, r.file_name)], split, r.file_name, i, str(getattr(r, f"caption_{i}"))))
    df = pd.DataFrame(rows, columns=["item_id", "split", "file_name", "caption_idx", "text"])
    idx = C.DATASETS / "wbs" / "clotho" / "index.parquet"
    if idx.exists():  # the keys must be the webdataset keys
        missing = set(df.item_id) - set(pd.read_parquet(idx, columns=["key"])["key"])
        if missing:
            raise KeyError(f"{len(missing)} caption item_ids not in {idx}, e.g. {sorted(missing)[:3]}")
    return df, sources


# dataset -> function returning (DataFrame with `text` plus metadata such as item_id, caption_idx; source records)
CAPTION_SOURCES = {"clotho": clotho_captions}
# dataset name (as in ~/datasets/wbs and ~/embeddings/audio) = bag-of-words folder -> species it covers
DATASETS = {
    "zebra_finch": ["zebra finch"],
    "meerkat": ["meerkat"],
    "egyptian_fruit_bat": ["Egyptian fruit bat"],
    "animal_sounds": ["dog", "giant otter"],
    "barkopedia_activity": ["dog"],
    "soundwel": ["pig"],
    "dolphinfree": ["short-beaked common dolphin"],
    "esc50": [],  # ESC-50 (50 environmental sound classes): text sets only, no bag-of-words folder
    "clotho": [],  # Clotho v2.1 audio captions (list `captions`)
    "urbansound8k": [],  # UrbanSound8K (10 classes): text sets only (zero-shot prompts)
}
MODELS_SPEC = {
    "qwen3_8b_mean": {"encoder": "qwen3-8b", "pooling": "mean", "backend": "hf"},
    "qwen3_32b_mean": {"encoder": "qwen3-32b", "pooling": "mean", "backend": "hf"},
    "gemma3_27b_mean": {"encoder": "gemma3-27b", "pooling": "mean", "backend": "hf"},
    "llama_13b_mean": {"encoder": "llama-13b", "pooling": "mean", "backend": "hf"},
    "qwen3_8b_gen": {"encoder": "qwen3-8b", "pooling": "gen", "backend": "local"},
    "qwen3_8b_paper_gen": {"encoder": "qwen3-8b", "pooling": "gen", "backend": "paper"},
    "qwen3_8b_paper_mean": {"encoder": "qwen3-8b", "pooling": "mean", "backend": "paper"},
    # the paper's two sentence encoders (src/hackatum/encoders/text/sentence_paper.py), final embedding only
    "mpnet_paper": {"encoder": "mpnet", "pooling": "st", "backend": "st"},
    "qwen3_emb_8b_paper": {"encoder": "qwen3-embedding-8b", "pooling": "st", "backend": "st"},
}
GEN = {"max_new_tokens": 128, "repeats": 3, "seed": 0}


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def manifest_revision(ckpt: Path) -> str:
    """HF revision of a checkpoint as recorded in ~/models/MANIFEST.md (no re-hashing of 16 GB)."""
    rel = f"{ckpt.relative_to(MODELS)}/config.json"
    for line in (MODELS / "MANIFEST.md").read_text().splitlines():
        if f"`{rel}`" in line:
            return line.split("|")[2].strip()
    return ""


def has_source(dataset: str, list_name: str) -> bool:
    if (BOW / dataset / f"{list_name}.yaml").exists():
        return True
    if list_name in text_sets.TEXT_SETS:
        try:
            text_sets.class_names(dataset)
            return True
        except KeyError:
            return False
    return list_name == "captions" and dataset in CAPTION_SOURCES


def build_list(dataset: str, list_name: str) -> tuple[pd.DataFrame, list[dict]]:
    """Rows (column `text` plus metadata) and source records of one (dataset, list)."""
    species = ", ".join(DATASETS.get(dataset, []))
    src = BOW / dataset / f"{list_name}.yaml"
    if src.exists():
        texts = yaml.safe_load(src.read_text())
        sources = [{"animal": species, "source": str(src.relative_to(REPO_ROOT)),
                    "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}]
        return pd.DataFrame({"animal": species, "text": texts}), sources
    if list_name in text_sets.TEXT_SETS:
        df = text_sets.build(dataset, list_name)
        h = hashlib.sha256("\n".join(df["text_id"] + "\t" + df["text"]).encode()).hexdigest()
        return df, [{"source": f"hackatum.text_sets.build({dataset!r}, {list_name!r})", "sha256": h}]
    if list_name == "captions" and dataset in CAPTION_SOURCES:
        return CAPTION_SOURCES[dataset]()
    raise FileNotFoundError(f"no source for {dataset}/{list_name}")


def write_list(dataset: str, list_name: str) -> list[str]:
    df, sources = build_list(dataset, list_name)
    df = df.reset_index(drop=True)
    df.insert(0, "row", range(len(df)))
    d = cache.text_list_dir(dataset, list_name)
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "texts.parquet", index=False)
    (d / "list.json").write_text(json.dumps({"dataset": dataset, "list": list_name, "n_texts": len(df),
                                             "sources": sources, "git_commit": git_commit()}, indent=1))
    return df["text"].tolist()


def padding_check(enc, texts: list[str]) -> dict:
    """Mean pooling must not depend on the batch: compare batch size 1 against one padded batch."""
    sub = texts[:4]
    a = enc.embed_mean(sub, batch_size=1)
    b = enc.embed_mean(sub, batch_size=len(sub))
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
    return {"padding_invariance_min_cosine": float(cos.min())}


def collapse_check(x: np.ndarray, limit: float = 0.999, max_rows: int = 2000) -> dict:
    """Flag layers in which ALL rows point the same way (min pairwise raw cosine > limit), e.g. an attention sink.
    Large lists use a fixed random sample of max_rows rows (all pairs of 29,645 rows x 37 layers take ~20 min on
    4 cores); a collapsed layer is collapsed in any sample."""
    if x.shape[1] < 3:
        return {"collapsed_layers": []}
    rows = np.arange(x.shape[1])
    if len(rows) > max_rows:
        rows = np.sort(np.random.RandomState(0).choice(len(rows), max_rows, replace=False))
    mins = []
    for k in range(x.shape[0]):  # per layer in float32 (x may be float16 from checkpoints)
        xk = x[k][rows].astype(np.float32)
        nk = xk / (np.linalg.norm(xk, axis=-1, keepdims=True) + 1e-12)
        mins.append(float((nk @ nk.T).min()))
    return {"collapsed_layers": [k for k, v in enumerate(mins) if v > limit],
            "min_pairwise_cosine_per_layer": [round(v, 4) for v in mins]}


def ckpt_dir(dataset: str, list_name: str, model: str) -> Path:
    """Hidden checkpoint folder of one output folder (removed after a successful save)."""
    final = cache.text_layer_dir(dataset, list_name, model)
    return final.with_name(f".{model}.ckpt")


def embed_checkpointed(fn, texts: list[str], folder: Path, chunk: int, key: dict) -> tuple[np.ndarray, list[dict]]:
    """Run fn(texts[a:b]) -> (x [L, b - a, d], stats) chunk by chunk and save every finished chunk (float16) to
    `folder`, so a crash or time limit only loses the chunk in progress. A restart reuses the saved chunks if `key`
    (texts hash, chunk size, encoder settings) is unchanged, else starts over. Chunks are multiples of the batch size,
    so the batches, and hence the results, are the same as in one uninterrupted call."""
    folder.mkdir(parents=True, exist_ok=True)
    kf = folder / "key.json"
    if kf.exists() and json.loads(kf.read_text()) != key:
        print(f"checkpoint {folder}: settings changed, starting over", flush=True)
        shutil.rmtree(folder)
        folder.mkdir(parents=True)
    kf.write_text(json.dumps(key, indent=1))
    parts, stats = [], []
    for a in range(0, len(texts), chunk):
        f = folder / f"chunk_{a:07d}.npy"
        sf = folder / f"chunk_{a:07d}.json"
        if f.exists() and sf.exists():
            parts.append(np.load(f))
            stats.append(json.loads(sf.read_text()))
            continue
        t = time.time()
        x, st = fn(texts[a:a + chunk])
        x = x.astype(np.float16)
        tmp = folder / f".chunk_{a:07d}.tmp.npy"
        np.save(tmp, x)
        tmp.rename(f)  # atomic: a chunk file is either complete or absent
        sf.write_text(json.dumps(st))
        parts.append(x)
        stats.append(st)
        print(f"  chunk {a // chunk + 1}/{-(-len(texts) // chunk)} ({min(a + chunk, len(texts))}/{len(texts)} texts) "
              f"{time.time() - t:.0f}s -> {f.name}", flush=True)
    return np.concatenate(parts, axis=1), stats


def merge_gen_stats(stats: list[dict]) -> dict:
    lens = [s["generated_tokens"] for s in stats]
    n = [s.get("n", 1) for s in stats]
    out = {"generated_tokens": {"min": min(l["min"] for l in lens), "max": max(l["max"] for l in lens),
                                "mean": float(np.average([l["mean"] for l in lens], weights=n)),
                                "share_at_limit": float(np.average([l["share_at_limit"] for l in lens], weights=n))},
           "examples": stats[0].get("examples", [])}
    return out


def save(dataset, list_name, model, x: np.ndarray, meta: dict) -> Path:
    final = cache.text_layer_dir(dataset, list_name, model)
    tmp = final.with_name(f".{model}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for k in range(x.shape[0]):
        np.save(tmp / f"layer_{k:02d}.npy", x[k].astype(np.float16))
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    return final


def build_catalog() -> Path:
    rows = []
    for m in sorted(TEXT_LAYERS.glob("*/*/*/meta.json")):
        meta = json.loads(m.read_text())
        gb = sum(f.stat().st_size for f in m.parent.glob("layer_*.npy")) / 1e9
        rows.append({k: meta.get(k) for k in ("dataset", "list", "model", "n_texts", "layers", "default_layer",
                                                "dim", "created")} | {"gb": round(gb, 4)})
    out = TEXT_LAYERS / "catalog.parquet"
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"catalog: {len(rows)} rows -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen3_8b_mean")
    ap.add_argument("--datasets", default="all", help=f"comma list or all ({', '.join(DATASETS)})")
    ap.add_argument("--lists", default="labels", help="comma list or all")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gen-repeats", type=int, default=1, help="paper_gen: prompt repeats (paper: 3, identical "
                    "under greedy decoding)")
    ap.add_argument("--gen-chunk", type=int, default=1024, help="paper_gen: texts per checkpoint chunk (rounded to "
                    "whole batches); finished chunks survive a crash or time limit")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--catalog", action="store_true", help="only rebuild catalog.parquet")
    args = ap.parse_args()
    if args.catalog:
        build_catalog()
        return
    models = [m.strip() for m in args.models.split(",")]
    datasets = list(DATASETS) if args.datasets == "all" else [d.strip() for d in args.datasets.split(",")]
    lists = list(LISTS) if args.lists == "all" else [l.strip() for l in args.lists.split(",")]
    unknown = [d for d in datasets if d not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset(s) {unknown}; known: {list(DATASETS)}")
    unknown = [m for m in models if m not in MODELS_SPEC] + [l for l in lists if l not in LISTS]
    if unknown:
        raise SystemExit(f"unknown model(s)/list(s) {unknown}; models: {list(MODELS_SPEC)}, lists: {list(LISTS)}")
    if args.lists == "all":
        lists = list(BOW_LISTS)  # "all" keeps its old meaning (the bag-of-words lists)
    pairs = [(ds, l) for ds in datasets for l in lists if has_source(ds, l)]
    for ds, l in [(ds, l) for ds in datasets for l in lists if (ds, l) not in pairs]:
        print(f"skip {ds}/{l}: no source (bag-of-words YAML, text set or captions)", flush=True)

    by_encoder = {}
    for m in models:
        by_encoder.setdefault((MODELS_SPEC[m]["backend"], MODELS_SPEC[m]["encoder"]), []).append(m)
    for (backend, enc_name), enc_models in by_encoder.items():
        todo = [(ds, l, m) for ds, l in pairs for m in enc_models
                if args.force or not (cache.text_layer_dir(ds, l, m) / "meta.json").exists()]
        if not todo:
            print(f"{enc_name}: nothing to do (use --force to recompute)")
            continue
        t0 = time.time()
        if backend == "hf":
            from hackatum.encoders.text import hf_llm
            enc = hf_llm.load(enc_name, device=args.device)
            enc_checks = enc.final_norm_check("alarm call")
            if not enc_checks["last_layer_is_post_norm"]:
                raise RuntimeError(f"{enc_name}: last hidden state is not post-norm: {enc_checks}")
        elif backend == "paper":
            from hackatum.encoders.text import qwen3_paper
            enc = qwen3_paper.load(enc_name, device=args.device)
            enc_checks = {}
        elif backend == "st":
            from hackatum.encoders.text import sentence_paper
            enc = sentence_paper.load(enc_name, device=args.device)
            enc_checks = {}
        else:
            from hackatum.encoders.text import qwen3_llm
            enc = qwen3_llm.load(enc_name, device=args.device)
            enc_checks = {}
        print(f"{enc_name}: loaded in {time.time() - t0:.0f}s {enc_checks}", flush=True)
        import torch
        for ds, l, m in todo:
            texts = write_list(ds, l)
            pooling = MODELS_SPEC[m]["pooling"]
            t1 = time.time()
            checks, extra = {}, {}
            if backend == "st":
                x = enc.embed(texts, batch_size=args.batch_size)
                extra = {"pooling": f"{enc.spec['pooling']} pooling + L2 norm as sentence-transformers does it "
                                    f"(no prompt, max_length {enc.spec['max_length']}); final embedding only",
                         "hf_repo": enc.repo, "model_class": enc.model_class,
                         "layer_note": "single layer: layer_00 = the final sentence embedding (L2-normalised)"}
            elif backend == "paper" and pooling == "gen":
                chunk = max(1, args.gen_chunk // args.batch_size) * args.batch_size  # whole batches per chunk

                def gen(part):
                    xg, st = enc.embed_gen(part, batch_size=args.batch_size, repeats=args.gen_repeats)
                    return xg, st | {"n": len(part)}
                key = {"texts_sha256": hashlib.sha256("\n".join(texts).encode()).hexdigest(), "chunk": chunk,
                       "batch_size": args.batch_size, "repeats": args.gen_repeats, "revision": enc.revision,
                       "prompt": qwen3_paper.AUDIO_PROMPT}
                x, chunk_stats = embed_checkpointed(gen, texts, ckpt_dir(ds, l, m), chunk, key)
                stats = merge_gen_stats(chunk_stats)
                extra = {"pooling": "generative token pooling (Wang et al. 2026) as in Schnaus et al. 2026: greedy "
                                    "decoding of <= 128 tokens, mean of the hidden states at the positions that "
                                    "produce each generated token (incl. EOS); HF generate + one forward pass",
                         "prompt": qwen3_paper.AUDIO_PROMPT, "paper_prompt": qwen3_paper.PAPER_IMAGE_PROMPT,
                         "chat_template": "user message, add_generation_prompt=True, enable_thinking=True",
                         "sampling": "greedy (do_sample=False)", "max_new_tokens": qwen3_paper.MAX_NEW_TOKENS,
                         "repeats": args.gen_repeats, "paper_repeats": 3, "hf_repo": enc.repo,
                         "model_class": enc.model_class, **stats}
            elif backend == "paper":
                x = enc.embed_mean(texts, batch_size=args.batch_size)
                checks = padding_check(enc, texts)
                extra = {"pooling": "the paper's qwen3-8b-mean: text as user message in the chat template "
                                    "(add_generation_prompt=False, enable_thinking=True), mean over ALL tokens incl. "
                                    "template tokens, left padding with corrected position_ids",
                         "hf_repo": enc.repo, "model_class": enc.model_class}
            elif pooling == "mean":
                x = enc.embed_mean(texts, batch_size=args.batch_size)
                checks = padding_check(enc, texts)
                if backend == "hf":
                    extra = {"pooling": "mean over the tokens of the bare text in each layer (no prompt, no chat "
                                        f"template); one {enc.sink_token} token is put in front to absorb the "
                                        "attention sink and is NOT pooled; right padding, default position_ids",
                             "sink_prefix": enc.sink_token, "hf_repo": enc.repo, "model_class": enc.model_class,
                             "devices": enc.gpus}
                else:
                    extra = {"pooling": "mean over the tokens of the bare text in each layer (no prompt, no chat "
                                        f"template); one {qwen3_llm.SINK_TOKEN} token is put in front to absorb the "
                                        "attention sink and is NOT pooled; left padding with corrected position_ids",
                             "sink_prefix": qwen3_llm.SINK_TOKEN}
            else:
                x, stats = enc.embed_gen(texts, batch_size=args.batch_size, **GEN)
                extra = {"pooling": "generative token pooling: mean of the hidden states at the positions that "
                                    "produce each generated token (incl. EOS), averaged over repeats",
                         "prompt": qwen3_llm.GEN_PROMPT, "chat_template": "user message, add_generation_prompt="
                         "True, enable_thinking=True", "sampling": "generation_config.json defaults, do_sample=True",
                         **GEN, **stats}
            finite = bool(np.isfinite(x).all())
            checks |= enc_checks | collapse_check(x)
            checks |= {"finite": finite, "rows_match": x.shape[1] == len(texts), "n_layer_files": int(x.shape[0]),
                       "mean_norm_per_layer": [round(float(np.linalg.norm(x[k].astype(np.float32), axis=-1).mean()), 3)
                                               for k in range(x.shape[0])]}
            if not finite or x.shape[1] != len(texts):
                raise RuntimeError(f"{ds}/{l}/{m}: check failed: {checks}")
            n_layers = x.shape[0]
            meta = {  # keys shared with ~/embeddings/audio/.../meta.json first
                "encoder": enc_name, "checkpoint": str(enc.path),
                "revision": enc.revision if backend in ("hf", "paper", "st") else manifest_revision(enc.path),
                "pooling": extra.pop("pooling"), "num_layers": n_layers - 1, "dim": int(x.shape[2]),
                "framework": "pytorch/transformers", "provenance": "self-supervised (language-model pretraining)",
                "model": m, "dataset": ds, "list": l, "animals": DATASETS[ds], "n_texts": len(texts),
                "layers": list(range(n_layers)), "last_layer": n_layers - 1, "default_layer": n_layers - 1,
                "dims": {str(k): int(x.shape[2]) for k in range(n_layers)},
                "dtype": "float16", "normalised": backend == "st", "model_dtype": enc.dtype, "batch_size": args.batch_size,
                **extra,
                "layer_note": extra.pop("layer_note", "layer_00 = token embeddings (input to block 1), layer_k = "
                                        "output of block k; the last layer is after the final RMSNorm (HF "
                                        "hidden_states[-1])"),
                "checks": checks,
                "gpu": torch.cuda.get_device_name() if args.device.startswith("cuda") else "cpu",
                "slurm_job": os.environ.get("SLURM_JOB_ID", ""), "embed_seconds": round(time.time() - t1, 1),
                "git_commit": git_commit(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            d = save(ds, l, m, x, meta)
            shutil.rmtree(ckpt_dir(ds, l, m), ignore_errors=True)  # checkpoints are no longer needed
            print(f"{ds:20s} {l:10s} {m:15s} n={len(texts):4d} layers={n_layers} d={x.shape[2]} "
                  f"{time.time() - t1:6.1f}s -> {d}", flush=True)
        del enc
        import gc
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
