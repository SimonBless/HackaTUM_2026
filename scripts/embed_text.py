"""Embed a text set with a text encoder and store it in the shared text cache.

    python -I scripts/embed_text.py --dataset esc50 --encoder qwen3-emb-4b --text-set descriptions_v1

--dataset, --encoder and --text-set accept comma-separated lists (or `all` for datasets / text sets);
the encoder is loaded once per encoder name. Output: hackatum.cache.text_dir(dataset, encoder, text_set)
with emb.npy (float16 [n_texts, d], L2-normalised), texts.parquet, info.json.
"""

import argparse
import hashlib
import subprocess
import sys

from hackatum import cache, text_sets
from hackatum.encoders import text as text_encoders

DATASETS = ("esc50", "zebra_finch", "meerkat", "watkins", "animal_sounds", "animal_mix", "inat_mini")


def _split(value: str, all_values) -> list[str]:
    return list(all_values) if value == "all" else [v.strip() for v in value.split(",") if v.strip()]


def _config_hash(dataset: str) -> str:
    h = hashlib.sha256()
    for p in (text_sets.CONFIGS / "class_names.yaml", text_sets.CONFIGS / "templates.yaml",
              text_sets.CONFIGS / "descriptions" / f"{dataset}.yaml",
              text_sets.CONFIGS / "descriptions_v2" / f"{dataset}.yaml",
              text_sets.CONFIGS / "descriptions_v3" / f"{dataset}.yaml"):
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(text_sets.CONFIGS.parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def run(datasets, encoder_names, sets, device="cuda", all_classes=False, load=text_encoders.load, save=cache.save_text):
    summary = []
    for enc_name in encoder_names:
        enc = load(enc_name, device=device)
        for ds in datasets:
            for ts in sets:
                texts = text_sets.build(ds, ts, all_classes=all_classes)
                emb = enc.embed(texts["text"].tolist())
                info = {**enc.info, "encoder": enc_name, "dataset": ds, "text_set": ts, "n_texts": len(texts),
                        "dim": int(emb.shape[1]), "n_classes": int(texts["label"].nunique()),
                        "all_classes": all_classes, "config_sha256_16": _config_hash(ds), "git_commit": _git_commit()}
                d = save(ds, enc_name, ts, emb, texts, info)
                summary.append((ds, enc_name, ts, emb.shape[0], emb.shape[1], texts["label"].nunique()))
                print(f"{ds:12s} {enc_name:20s} {ts:16s} n={emb.shape[0]:5d} d={emb.shape[1]:5d} "
                      f"classes={texts['label'].nunique():3d} -> {d}", flush=True)
        del enc
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help=f"comma list or 'all' ({','.join(DATASETS)})")
    ap.add_argument("--encoder", required=True, help=f"comma list of {sorted(text_encoders.REGISTRY)}")
    ap.add_argument("--text-set", required=True, help=f"comma list or 'all' ({','.join(text_sets.TEXT_SETS)})")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--all-classes", action="store_true", help="include classes marked exclude: true")
    a = ap.parse_args(argv)
    run(_split(a.dataset, DATASETS), _split(a.encoder, text_encoders.REGISTRY), _split(a.text_set, text_sets.TEXT_SETS),
        device=a.device, all_classes=a.all_classes)


if __name__ == "__main__":
    sys.exit(main())
