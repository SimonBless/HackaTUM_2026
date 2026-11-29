"""Window-level "does this window contain an animal sound?" score from CLAP2-Large (annotation `animal_clap2l`).

For every window, the projected clap2_large audio embedding (key `final_key`, L2-normalised) is compared with the
CLAP2-Large text embeddings of two caption sets (configs/animal_captions.yaml): animal sounds and non-animal sounds
(noise, silence, weather, speech, music, machines). Columns written per window (row-aligned with windows.parquet):

    animal_sim    mean cosine to the animal captions
    noise_sim     mean cosine to the non-animal captions
    p_animal      class-balanced softmax over all captions with CLAP2's logit scale s:
                      p = A / (A + N),  A = mean_{j in animal} exp(s cos_j),  N = mean_{j in non-animal} exp(s cos_j)
                  i.e. the softmax summed over the animal captions, with both classes at prior 1/2 however many
                  captions each has (= zero-shot two-class probability with "mean over prompts" in exp space)
    p_animal_std  uncertainty: jackknife standard error of p_animal over captions (drop one caption at a time,
                  recompute p, std * sqrt(m-1)). High when the answer depends on which captions are used,
                  i.e. near the decision boundary or when captions disagree; ~0 when every caption agrees.
    top_caption   the single closest caption (string)

Only numpy here (no torch), so the scoring is testable on CPU; the text tower is loaded in `text_embeddings`.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from audio_pipeline import emb_store as es

CAPTIONS = Path(__file__).resolve().parents[1] / "configs" / "animal_captions.yaml"
NAME = "animal_clap2l"
MODEL = "clap2_large"
CLAP2_LOGIT_SCALE = 111.479  # exp(logit_scale) of clap2-large-audioxl-s1B; the run reads it from the model


# ------------------------------------------------------------------ captions
def load_captions(path: Path = CAPTIONS) -> dict:
    """{version, name, model, animal: [...], non_animal: [...], hash, path}."""
    cfg = yaml.safe_load(Path(path).read_text())
    canon = json.dumps({"animal": cfg["animal"], "non_animal": cfg["non_animal"]}, sort_keys=True)
    return dict(cfg, hash=hashlib.sha256(canon.encode()).hexdigest()[:12], path=str(path))


def caption_list(caps: dict) -> tuple[list[str], np.ndarray]:
    texts = list(caps["animal"]) + list(caps["non_animal"])
    is_animal = np.array([True] * len(caps["animal"]) + [False] * len(caps["non_animal"]))
    return texts, is_animal


# ------------------------------------------------------------------ scoring (pure numpy)
def score(audio: np.ndarray, text: np.ndarray, is_animal: np.ndarray, logit_scale: float = CLAP2_LOGIT_SCALE,
          texts: list[str] | None = None) -> pd.DataFrame:
    """audio [n, d], text [m, d] (normalised here), is_animal [m] bool -> DataFrame of the columns above."""
    a = np.asarray(audio, np.float32)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    t = np.asarray(text, np.float32)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    is_animal = np.asarray(is_animal, bool)
    na, nn = int(is_animal.sum()), int((~is_animal).sum())
    if na < 2 or nn < 2:
        raise ValueError("need at least 2 captions per class (jackknife)")
    cos = a @ t.T                                                    # [n, m]
    z = logit_scale * cos.astype(np.float64)                         # float64: the jackknife subtracts sums
    e = np.exp(z - z.max(axis=1, keepdims=True))                     # common shift per row, cancels in ratios
    sa, sn = e[:, is_animal].sum(1), e[:, ~is_animal].sum(1)
    p = (sa / na) / (sa / na + sn / nn)
    # jackknife: drop caption j (from its class), recompute p
    ea, en = e[:, is_animal], e[:, ~is_animal]
    A_drop = (sa[:, None] - ea) / (na - 1)                           # [n, na]
    p_drop_a = A_drop / (A_drop + (sn / nn)[:, None])
    N_drop = (sn[:, None] - en) / (nn - 1)                           # [n, nn]
    p_drop_n = (sa / na)[:, None] / ((sa / na)[:, None] + N_drop)
    pj = np.concatenate([p_drop_a, p_drop_n], axis=1)                # [n, m]
    m = pj.shape[1]
    p_std = np.sqrt((m - 1) / m * ((pj - pj.mean(1, keepdims=True)) ** 2).sum(1))
    out = pd.DataFrame({"animal_sim": cos[:, is_animal].mean(1), "noise_sim": cos[:, ~is_animal].mean(1),
                        "p_animal": p, "p_animal_std": p_std})
    out = out.astype(np.float32)
    if texts is not None:
        out["top_caption"] = pd.Categorical.from_codes(cos.argmax(1), categories=list(texts))
    return out


# ------------------------------------------------------------------ text tower (hk-text env)
def text_cache_dir() -> Path:
    return es.STORE / "_text_cache"  # embeddings/text/ is not group-writable


def text_embeddings(caps: dict, device: str = "cpu") -> tuple[np.ndarray, float, dict]:
    """CLAP2-Large text embeddings [m, d] of the captions (cached by caption hash), logit scale, text-tower info."""
    texts, _ = caption_list(caps)
    cache = text_cache_dir() / f"{caps['name']}_{caps['model']}_{caps['hash']}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["texts"]) == texts:
            return z["emb"], float(z["logit_scale"]), json.loads(str(z["info"]))
    from hackatum.encoders.text import clap as text_clap

    enc = text_clap.load(device=device, variant=caps["model"])
    emb = enc.embed(texts)
    scale = float(enc.model.logit_scale.exp().item())
    info = dict(enc.info, logit_scale=scale, device=device, dim=int(emb.shape[1]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f".{cache.stem}.{os.getpid()}.npz")
    np.savez(tmp, emb=emb, texts=np.array(texts), logit_scale=scale, info=json.dumps(info))
    os.replace(tmp, cache)
    return emb, scale, info


# ------------------------------------------------------------------ store
def ann_paths(dataset: str, window: str) -> tuple[Path, Path]:
    d = es.window_dir(dataset, window) / "annotations"
    return d / f"{NAME}.parquet", d / f"{NAME}.json"


def is_done(dataset: str, window: str) -> bool:
    return all(p.exists() for p in ann_paths(dataset, window))


def ready(dataset: str, window: str) -> bool:
    """clap2_large is finished for this (dataset, window)."""
    return (es.model_dir(dataset, window, MODEL) / "meta.json").exists()


def annotate(dataset: str, window: str, caps: dict, text: np.ndarray, logit_scale: float, text_info: dict,
             overwrite: bool = False, chunk: int = 200_000) -> Path:
    """Score every window of (dataset, window) and store annotations/animal_clap2l.parquet + .json."""
    meta = es.info(dataset, window, MODEL)
    key = int(meta.get("final_key", meta["last_layer"]))
    X = np.load(es.model_dir(dataset, window, MODEL) / f"layer_{key:02d}.npy", mmap_mode="r")
    texts, is_animal = caption_list(caps)
    parts = [score(np.asarray(X[i:i + chunk], np.float32), text, is_animal, logit_scale, texts)
             for i in range(0, X.shape[0], chunk)]
    df = pd.concat(parts, ignore_index=True)
    df["top_caption"] = pd.Categorical(df.top_caption, categories=texts)
    df.insert(0, "row", np.arange(len(df)))
    p_parquet, p_json = ann_paths(dataset, window)
    if p_json.exists() and overwrite:
        p_json.unlink()
    # the json is written last and marks the annotation done; a parquet without json is from an interrupted run
    es.add_annotation(dataset, window, NAME, df, overwrite=overwrite or not p_json.exists())
    summary = dict(name=NAME, dataset=dataset, window=window, n_windows=len(df),
                   columns=dict(animal_sim="mean cosine to animal captions",
                                noise_sim="mean cosine to non-animal captions",
                                p_animal="class-balanced softmax over all captions (logit scale), summed over animal",
                                p_animal_std="jackknife std error of p_animal over captions",
                                top_caption="closest caption"),
                   captions=dict(path=str(Path(caps["path"]).name), version=caps["version"], hash=caps["hash"],
                                 animal=caps["animal"], non_animal=caps["non_animal"]),
                   audio=dict(model=MODEL, layer=key, checkpoint=meta.get("checkpoint"),
                              preprocessing=meta.get("preprocessing"), store_dtype=meta.get("dtype")),
                   text=text_info, logit_scale=logit_scale,
                   stats=dict(p_animal_mean=float(df.p_animal.mean()), frac_p_gt_0_5=float((df.p_animal > 0.5).mean())),
                   created=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    p_json.write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return p_parquet
