"""Label-free check of the fbank normalisation for eat-all: EAT's own pretraining loss under each candidate.

    conda activate hk-eat
    python -I scripts/eat_norm_check.py --n 96

ESP lists (x - mean) / (2 * std) with mean/std -5.553/4.606 for eat-all (train_config.yaml, avex official config),
-7.343/4.412 for eat-bio, and EAT's AudioSet default is -4.268/4.569. The constants the model was trained with
should give the lowest loss. Same clips and same masks (RNG reseeded per candidate) for every candidate; data goes through EAT's own task/dataset (precomputed inverse block masks), exactly as in training. A randomly
initialised model is included as a sanity baseline (the loaded weights must beat it clearly).
Data: MeerKAT smoke shards (training distribution) and ESC-50 clips (closer to ESP's pretraining audio).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from hackatum import manifest
from hackatum.finetune import eat_fairseq as ef

CANDIDATES = {"eat-all (ESP)": (-5.553, 4.606), "eat-bio (ESP)": (-7.343, 4.412), "AudioSet (EAT)": (-4.268, 4.569)}


def esc50_tsv(path: Path, n: int, seed: int = 0) -> Path:
    import soundfile as sf

    df = manifest.load("esc50").sample(n=n, random_state=seed)
    lines = [f"{p}\t{sf.info(p).frames}" for p in df["audio_path"]]
    path.write_text("/\n" + "\n".join(l.lstrip("/") for l in lines) + "\n")
    return path


def subset_tsv(src: Path, path: Path, n: int) -> Path:
    lines = src.read_text().splitlines()
    path.write_text("\n".join(lines[: n + 1]) + "\n")
    return path


def dataset(work: Path, split: str, mean: float, std: float):
    """The exact training input pipeline: EAT's task builds MaeImageDataset (precomputed inverse block masks)."""
    from fairseq import tasks

    cfg = ef.compose_cfg({"task.data": str(work), "task.norm_mean": str(mean), "task.norm_std": str(std)})
    task = tasks.setup_task(cfg.task)
    task.load_dataset(split)
    return task.dataset(split)


@torch.no_grad()
def mean_loss(model, ds, batch: int = 8, seed: int = 0) -> dict:
    np.random.seed(seed)  # identical masks for every candidate
    torch.manual_seed(seed)
    tot, parts, n = 0.0, {}, 0
    for j in range(0, len(ds), batch):
        sample = ds.collater([ds[i] for i in range(j, min(len(ds), j + batch))])
        net_input = {k: v.cuda() for k, v in sample["net_input"].items()}
        with torch.autocast("cuda", dtype=torch.float16):
            r = model(**net_input)
        ss = float(r["sample_size"])
        b = len(sample["id"])
        for k, v in r["losses"].items():
            parts[k] = parts.get(k, 0.0) + float(v.float().sum()) / ss * b
        tot += sum(float(v.float().sum()) for v in r["losses"].values()) / ss * b
        n += b
    return {"loss": tot / n, **{k: v / n for k, v in parts.items()}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--data", type=Path, default=Path.home() / "embeddings/eat_data/meerkat_smoke/train.tsv")
    p.add_argument("--work", type=Path, default=Path.home() / "embeddings/eat_runs/norm_check")
    a = p.parse_args(argv)
    os.umask(0o002)
    a.work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = ef.compose_cfg()
    _, trained = ef.build_model(cfg)
    ef.load_esp_weights(trained)
    torch.manual_seed(0)
    _, random_init = ef.build_model(cfg)
    tsvs = {"meerkat": subset_tsv(a.data, a.work / "meerkat.tsv", a.n), "esc50": esc50_tsv(a.work / "esc50.tsv", a.n)}
    out = {}
    for model_name, model in (("eat-all weights", trained), ("random init", random_init)):
        model.cuda().eval()
        for data_name, tsv in tsvs.items():
            for cand, (m, s) in CANDIDATES.items():
                if model_name == "random init" and cand != "eat-all (ESP)":
                    continue
                r = mean_loss(model, dataset(a.work, data_name, m, s))
                out[f"{model_name} | {data_name} | {cand}"] = r
                print(f"{model_name:16s} {data_name:8s} {cand:16s} loss {r['loss']:.4f}", flush=True)
        model.cpu()
    (a.work / "norm_check.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {a.work / 'norm_check.json'}")


if __name__ == "__main__":
    main()
