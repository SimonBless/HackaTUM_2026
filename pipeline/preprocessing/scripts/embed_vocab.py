"""Build a word vocabulary and embed every word with every available text encoder.

Vocabulary `wordfreq_en50k`: the 50,000 most frequent English words (wordfreq, lowercase a-z only), sorted by
frequency so that any top-N cut is a row prefix (hackatum.vocab.load(..., top=N)).

Vocabulary `imagenet1k`: the 1000 ImageNet-1k class names as cleaned by OpenAI for CLIP zero-shot evaluation
(shipped as open_clip.zero_shot_metadata.IMAGENET_CLASSNAMES). Two names occur twice ("missile", "sunglasses"),
so the vocabulary has 998 unique words; `source_ids` keeps the ImageNet class indices of each word.

Output layout and loader: src/hackatum/vocab.py (HK_WORK/vocab/<vocab>/<prompt>/<encoder>.npy).

    PY=~/miniconda3/envs/hk-text/bin/python
    $PY -I pipeline/preprocessing/scripts/embed_vocab.py                       # all encoders, prompts word+photo
    $PY -I pipeline/preprocessing/scripts/embed_vocab.py --encoders clap2_xs --force

Existing <encoder>.npy files are skipped unless --force.
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from hackatum import vocab
from hackatum.encoders import text as text_encoders
from hackatum.paths import REPO_ROOT

# every text encoder whose weights are on the atcremers storage (the hf_llm LLMs are only staged on LRZ DSS)
ENCODERS = ["qwen3-emb-0.6b", "qwen3-emb-4b", "qwen3-emb-8b", "clap_htsat_unfused", "larger_clap_general",
            "clap2_xs", "clap2_small", "clap2_large", "biolingual"]


def build_imagenet1k() -> tuple[pd.DataFrame, dict]:
    import open_clip
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES

    ids: dict[str, list[int]] = {}
    for i, w in enumerate(IMAGENET_CLASSNAMES):
        ids.setdefault(w, []).append(i)
    df = pd.DataFrame({"row": range(len(ids)), "word": list(ids), "source_ids": list(ids.values())})
    info = {"name": "imagenet1k", "n_words": len(df), "n_source_classes": len(IMAGENET_CLASSNAMES),
            "source": f"open_clip {open_clip.__version__} zero_shot_metadata.IMAGENET_CLASSNAMES "
                      "(OpenAI CLIP's cleaned ImageNet-1k class names)",
            "duplicates_merged": {w: v for w, v in ids.items() if len(v) > 1},
            "sha256_words": hashlib.sha256("\n".join(df["word"]).encode()).hexdigest()}
    return df, info


def build_wordnet() -> tuple[pd.DataFrame, dict]:
    """Every lemma of Princeton WordNet 3.0 (index.noun/verb/adj/adv), underscores as spaces. Nothing is filtered
    here: `pos`, `n_senses` and `semcor_count` (occurrences in the sense-tagged SemCor corpus, from index.sense; a
    rough frequency) are kept so that users of the vocabulary filter themselves."""
    import tarfile

    from hackatum.paths import DATASETS

    tar = DATASETS / "wordnet" / "WNdb-3.0.tar.gz"
    pos_of, senses, offsets, count = {}, {}, {}, {}
    with tarfile.open(tar) as t:
        for pos, letter in (("noun", "n"), ("verb", "v"), ("adj", "a"), ("adv", "r")):
            for line in t.extractfile(f"dict/index.{pos}").read().decode().splitlines():
                if line.startswith("  "):  # licence header
                    continue
                f = line.split()
                lemma, n_syn, n_ptr = f[0], int(f[2]), int(f[3])
                pos_of.setdefault(lemma, []).append(letter)
                senses[lemma] = senses.get(lemma, 0) + n_syn
                offsets.setdefault(lemma, []).extend(letter + o for o in f[6 + n_ptr:])
        for line in t.extractfile("dict/index.sense").read().decode().splitlines():
            key, _, _, tag_cnt = line.split()
            lemma = key.split("%")[0]
            count[lemma] = count.get(lemma, 0) + int(tag_cnt)
    lemmas = sorted(pos_of)
    df = pd.DataFrame({"row": range(len(lemmas)), "word": [w.replace("_", " ") for w in lemmas],
                       "source_ids": [offsets[w] for w in lemmas], "pos": ["".join(pos_of[w]) for w in lemmas],
                       "n_senses": [senses[w] for w in lemmas], "semcor_count": [count.get(w, 0) for w in lemmas]})
    assert df["word"].is_unique
    info = {"name": "wordnet", "n_words": len(df), "source": f"Princeton WordNet 3.0 database files ({tar}); "
            "all lemmas of index.noun/verb/adj/adv, '_' -> ' '; source_ids = <pos letter><synset offset>",
            "licence": "WordNet 3.0 licence (free use with attribution)",
            "sha256_words": hashlib.sha256("\n".join(df["word"]).encode()).hexdigest()}
    return df, info


def build_handmade(name: str):
    """A hand-made baseline word list of the bridge experiments (configs/vocab/<name>.yaml), with its categories."""
    def build() -> tuple[pd.DataFrame, dict]:
        import yaml

        path = REPO_ROOT / "configs" / "vocab" / f"{name}.yaml"
        cats = yaml.safe_load(path.read_text())["categories"]
        rows = [(str(w), c) for c, ws in cats.items() for w in ws]
        df = pd.DataFrame({"row": range(len(rows)), "word": [w for w, _ in rows],
                           "source_ids": [[i] for i in range(len(rows))], "category": [c for _, c in rows]})
        assert df["word"].is_unique, df["word"][df["word"].duplicated()].tolist()
        info = {"name": name, "n_words": len(df), "source": f"hand-made list, {path.relative_to(REPO_ROOT)}",
                "categories": {c: len(ws) for c, ws in cats.items()},
                "sha256_words": hashlib.sha256("\n".join(df["word"]).encode()).hexdigest()}
        return df, info
    return build


def build_tiered(name: str):
    """A hand-made list with nested sizes (configs/vocab/<name>.yaml, `tiers`: {20: [...], 50: [...], ...}). Rows are
    ordered by tier, so the first N rows are the N-word vocabulary; the column `tier` holds the smallest size a word
    belongs to."""
    def build() -> tuple[pd.DataFrame, dict]:
        import yaml

        path = REPO_ROOT / "configs" / "vocab" / f"{name}.yaml"
        tiers = yaml.safe_load(path.read_text())["tiers"]
        rows = [(w, int(t)) for t in sorted(tiers, key=int) for w in tiers[t]]
        assert all(isinstance(w, str) for w, _ in rows), [w for w, _ in rows if not isinstance(w, str)]
        df = pd.DataFrame({"row": range(len(rows)), "word": [w for w, _ in rows],
                           "source_ids": [[i] for i in range(len(rows))], "tier": [t for _, t in rows]})
        assert df["word"].is_unique, df["word"][df["word"].duplicated()].tolist()
        assert all(int((df.tier <= int(t)).sum()) == int(t) for t in tiers), "every tier must fill up to its size"
        info = {"name": name, "n_words": len(df), "source": f"hand-made list, {path.relative_to(REPO_ROOT)}",
                "sizes": sorted(int(t) for t in tiers),
                "sha256_words": hashlib.sha256("\n".join(df["word"]).encode()).hexdigest()}
        return df, info
    return build


def build_wordfreq_en50k(n: int = 50_000) -> tuple[pd.DataFrame, dict]:
    """The n most frequent English words of wordfreq's `large` list that are lowercase a-z only (drops numbers,
    contractions, punctuation and tokens with accents), in wordfreq's frequency order."""
    import re

    from importlib.metadata import version

    import wordfreq

    candidates = wordfreq.top_n_list("en", 2 * n, wordlist="large")
    kept = [w for w in candidates if re.fullmatch(r"[a-z]+", w)][:n]
    if len(kept) < n:
        raise SystemExit(f"only {len(kept)} words pass the filter in the top {2 * n}")
    zipf = [wordfreq.zipf_frequency(w, "en", wordlist="large") for w in kept]
    df = pd.DataFrame({"row": range(n), "word": kept, "rank": range(1, n + 1), "zipf": zipf})
    info = {"name": f"wordfreq_en{n // 1000}k", "n_words": n,
            "source": f"wordfreq {version('wordfreq')} top_n_list('en', wordlist='large') "
                      "(Wikipedia, subtitles, news, books, web, Twitter, Reddit; data frozen 2021)",
            "filter": "lowercase a-z only (regex [a-z]+); order = wordfreq frequency order",
            "n_candidates_scanned": candidates.index(kept[-1]) + 1,
            "zipf_range": [min(zipf), max(zipf)],
            "licence": "wordfreq code Apache-2.0, data CC-BY-SA 4.0",
            "sha256_words": hashlib.sha256("\n".join(kept).encode()).hexdigest()}
    return df, info


VOCABS = {"imagenet1k": build_imagenet1k, "wordfreq_en50k": build_wordfreq_en50k, "wordnet": build_wordnet,
          "basic_communication_v1": build_tiered("basic_communication_v1"),
          "basic_communication_v2": build_tiered("basic_communication_v2"),
          "basic_communication_v3": build_tiered("basic_communication_v3"),
          "dog_translator_v1": build_handmade("dog_translator_v1"),
          "animal_translator_v1": build_handmade("animal_translator_v1")}
DEFAULT_PROMPTS = {"imagenet1k": "word,photo", "wordfreq_en50k": "word"}   # other vocabularies: word,photo


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def write_vocab(name: str) -> pd.DataFrame:
    df, info = VOCABS[name]()
    d = vocab.vocab_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "words.parquet").exists():
        old = vocab.words(name)
        if old["word"].tolist() != df["word"].tolist():
            raise SystemExit(f"{d}/words.parquet differs from the freshly built list; refusing to mix row orders")
    else:
        df.to_parquet(d / "words.parquet", index=False)
        info["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        (d / "vocab.json").write_text(json.dumps(info, indent=2))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocab", default="imagenet1k", choices=sorted(VOCABS))
    ap.add_argument("--encoders", default=",".join(ENCODERS))
    ap.add_argument("--prompts", default=None, help=f"comma list of {list(vocab.PROMPTS)}; default per vocab "
                                                    f"{DEFAULT_PROMPTS}")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    os.umask(0o002)  # AGENTS.md D5

    df = write_vocab(a.vocab)
    words = df["word"].tolist()
    prompts = [p for p in (a.prompts or DEFAULT_PROMPTS.get(a.vocab, "word,photo")).split(",") if p]
    for enc_name in [e for e in a.encoders.split(",") if e]:
        todo = [p for p in prompts if a.force or not (vocab.vocab_dir(a.vocab) / p / f"{enc_name}.npy").exists()]
        if not todo:
            print(f"{enc_name:20s} done, skipping", flush=True)
            continue
        t0 = time.time()
        if enc_name in text_encoders.REGISTRY:
            enc = text_encoders.load(enc_name, device=a.device)
        else:  # biolingual: a CLAP text tower known to the CLAP loader but not listed in the text registry
            from hackatum.encoders.text import clap
            enc = clap.load(device=a.device, variant=enc_name)
            if enc_name == "biolingual":
                enc.info["hf_repo"] = "davidrrobinson/BioLingual@808bb50859"
        for p in todo:
            template = vocab.PROMPTS[p]
            x = enc.embed([template.format(w) for w in words]).astype(np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            assert x.shape[0] == len(words) and np.isfinite(x).all(), (enc_name, p, x.shape)
            out = vocab.vocab_dir(a.vocab) / p
            out.mkdir(parents=True, exist_ok=True)
            meta = {**enc.info, "encoder": enc_name, "vocab": a.vocab, "prompt": p, "template": template,
                    "n_words": len(words), "dim": int(x.shape[1]), "dtype": "float32", "l2_normalised": True,
                    "git_commit": git_commit(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            np.save(out / f"{enc_name}.tmp.npy", x)
            os.replace(out / f"{enc_name}.tmp.npy", out / f"{enc_name}.npy")
            (out / f"{enc_name}.json").write_text(json.dumps(meta, indent=2, default=str))
            print(f"{enc_name:20s} {p:6s} n={x.shape[0]} d={x.shape[1]:5d} ({time.time() - t0:.0f}s)", flush=True)
        del enc
        import torch
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
