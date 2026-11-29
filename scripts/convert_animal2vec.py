"""One-time conversion of the raw animal2vec MeerKAT *pretrained* checkpoint into a2v2's native format.

    conda run -n hk-a2v python -I scripts/convert_animal2vec.py \
        --config ~/hk-external/a2v2/configs/MeerKAT/a2v_large_pretrain_best.yaml [--src RAW.pt] [--dst NATIVE.pt]

Step A of docs/audio-encoders-deep-research.md §3.2 turned out to be unnecessary: the released checkpoint pickles
only plain dicts/lists and tensors (no fairseq or OmegaConf classes), so a2v2's converter reads it directly
(`torch.load(weights_only=False)`). a2v2 rejects the embedded fairseq cfg (unknown field `_name`), so pass the
repository YAML; all architecture fields of that YAML were checked against the embedded cfg (identical).
Result on 2026-11-28: mapped=674 missing=0 omitted=0 (student + decoder + EMA teacher).
Writes NATIVE.pt plus NATIVE.json (sha256 of source and output, a2v2 commit, conversion report).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from hackatum.encoders.audio.animal2vec import A2V2_COMMIT, CONVERTED_CHECKPOINT, RAW_CHECKPOINT, sha256_file


def a2v2_commit() -> str:
    import a2v2

    root = Path(a2v2.__file__).resolve().parents[1]
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    from a2v2.workflows import convert_checkpoint

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=RAW_CHECKPOINT)
    ap.add_argument("--dst", type=Path, default=CONVERTED_CHECKPOINT)
    ap.add_argument("--config", type=Path, default=None, help="a2v2 YAML (default: cfg stored in the checkpoint)")
    a = ap.parse_args(argv)

    commit = a2v2_commit()
    if commit != A2V2_COMMIT:
        print(f"WARNING: a2v2 at {commit}, pinned {A2V2_COMMIT}", file=sys.stderr)
    t = time.time()
    rep = convert_checkpoint(a.src, a.dst, config_path=a.config, stage="pretrain")
    print(f"converted in {time.time() - t:.0f}s: mapped={rep.mapped} missing={len(rep.missing)} "
          f"omitted={len(rep.omitted)}")
    meta = {
        "source": str(a.src),
        "source_sha256": sha256_file(a.src),
        "converted": str(a.dst),
        "sha256": sha256_file(a.dst),
        "a2v2_repo": "https://github.com/julian-carpenter/a2v2",
        "a2v2_commit": commit,
        "stage": rep.stage,
        "config": str(a.config) if a.config else "embedded checkpoint cfg",
        "mapped": rep.mapped,
        "missing": list(rep.missing),
        "omitted": list(rep.omitted),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    a.dst.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "omitted"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
