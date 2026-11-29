"""Audio version of Schnaus et al. 2026 ("Shared Geometry as a Rosetta Stone"): GeoWarP between an audio encoder (X)
and a text encoder (Y), run through the paper's OWN experiment code (vendored `unpaired-rosetta/experiments`).

What this module adds is only the data side; fitting, splits, pairs and metrics are the paper's code:

1. `export(cfg)` turns our embedding stores into the paper's storage format
   `<root>/embeddings/<dataset>/<modality>/<model>.pt` (bfloat16, `[N, d]` or `[N, T, d]` NaN-padded):
     <name>_train/audio/<x>.pt, <name>_train/language/<y>.pt   paired training corpus (row i = item i)
     <name>_val/{audio,language}/..., <name>_val/labels.pt      paired validation corpus + labels (label transfer)
     <name>_zs/audio/<x>.pt, <name>_zs/labels.pt,
     <name>_zs/language_prompts/<y>.pt                          zero-shot classification (class prompts [C, T, d])
   Audio comes from ~/embeddings/audio (pipeline layout) or, as a fallback, ~/embeddings/emb/audio (older layout);
   text from ~/embeddings/text/<dataset>/<list>/<model>/ (pipeline/preprocessing/scripts/embed_text_layers.py).
2. `runs(cfg)` lists the paper's `AlignmentRun`s (unpaired, few-pair, supervised reference) and `run_one` executes
   one with `experiments.alignment.run_alignment`: disjoint halves of one permutation of the training corpus, the
   aligner sees only the two unpaired halves (+ p known pairs), FOSCTTM / mean rank on the shuffled paired validation
   set, zero-shot top-1/top-5 and label transfer.
3. `geometry(cfg)` computes the paper's four geometry scores (CKA, mutual k-NN, TSI, QSI) on the centred paired
   validation set.

Item texts ("captions"). The paper's corpora pair every image with its own captions. Two modes:
  by_item     the text list has an `item_id` column; all texts of an item are its captions (Clotho-style corpora).
  class_pool  only class-level texts exist (ESC-50): each item gets `texts_per_item` texts of ITS class, drawn
              without repetition from the class's pool (fixed seed, independent of the run seed), so the text side
              is a cloud of distinct sentences whose class frequencies follow the audio. Labels are used only to build
              this pseudo-caption corpus and for evaluation; the aligner never sees them.

The config format is documented in pipeline/alignment/configs/rosetta_esc50.yaml.
"""

from __future__ import annotations

import json
import os
import sys
import types
from dataclasses import asdict
from pathlib import Path

from hackatum.paths import EMBEDDINGS, MANIFESTS, REPO_ROOT, TEXT_LAYERS, WORK

ROSETTA_DIR = REPO_ROOT / "unpaired-rosetta"
if str(ROSETTA_DIR) not in sys.path:
    sys.path.insert(0, str(ROSETTA_DIR))
import unpaired_rosetta  # noqa: E402,F401  (sets the determinism flags before torch is imported)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

AUDIO_NEW = WORK / "audio"  # ~/embeddings/audio/<dataset>/<window>/<model>/layer_XX.npy
AUDIO_OLD = EMBEDDINGS / "audio"  # ~/embeddings/emb/audio/<dataset>/<model>/<variant>/layer_<k>.npy
PROMPT_FOLDER = "language_prompts"


# --------------------------------------------------------------------------------------------------- config / names
def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    # $HK_WORK = the shared embedding root (hackatum.paths.WORK), so another account resolves the same folder
    os.environ.setdefault("HK_WORK", str(WORK))
    cfg["storage"] = str(Path(os.path.expanduser(os.path.expandvars(cfg.get("storage", "$HK_WORK/rosetta")))))
    return cfg


def x_name(a: dict) -> str:
    return a["name"] + ("" if str(a.get("layer", "last")) == "last" else f"_L{a['layer']}")


def y_name(model: str, cfg: dict) -> str:
    layer = str(cfg["text"].get("layer", "last"))
    return f"{model}__{cfg['text']['corpus']['list']}" + ("" if layer == "last" else f"_L{layer}")


def datasets(cfg: dict) -> dict:
    n = cfg["name"]
    return {"train": f"{n}_train", "val": f"{n}_val", "zs": f"{n}_zs"}


def zero_shot_specs(cfg: dict) -> list[dict]:
    """The zero-shot sets: `zero_shot` is one spec or a list of specs; each gets a storage dataset name
    `<name>_zs` (single unnamed spec, as in the ESC-50 config) or `<name>_zs_<spec name>`."""
    zs = cfg.get("zero_shot", {"items": "val"})
    specs = zs if isinstance(zs, list) else [zs]
    out = []
    for z in specs:
        tag = z.get("name")
        out.append({**z, "dataset": f"{cfg['name']}_zs" + (f"_{tag}" if tag else ""),
                    "label_name": tag or "zs"})
    return out


# ------------------------------------------------------------------------------------------------------- loading
def load_items(spec: dict) -> pd.DataFrame:
    """Items (clip_id, label or None, part in {train, val}), sorted by clip_id.

    spec: {manifest: <name>} reads ~/embeddings/manifests/<name>.parquet, {wds: <name>} reads the webdataset index
    ~/datasets/wbs/<name>/index.parquet (key -> clip_id). Optional `label` column (evaluation only) and `validation`
    {column, values} (rows matching it form the paired validation set; without it every item is in `train`)."""
    if "manifest" in spec:
        m = pd.read_parquet(MANIFESTS / f"{spec['manifest']}.parquet")
        m = m.rename(columns={spec.get("id", "clip_id"): "clip_id"})
    else:
        from hackatum.paths import DATASETS
        m = pd.read_parquet(DATASETS / "wbs" / spec["wds"] / "index.parquet").rename(columns={"key": "clip_id"})
    m["clip_id"] = m["clip_id"].astype(str)
    if spec.get("label_from_key"):  # e.g. UrbanSound8K: classID = 2nd field of the key, mapped to a class code
        lk = spec["label_from_key"]
        ids = m["clip_id"].str.split(lk.get("sep", "-")).str[int(lk["field"])]
        m["label"] = ids.map({str(k): v for k, v in lk["map"].items()})
        if m["label"].isna().any():
            raise ValueError(f"unmapped label ids {sorted(set(ids[m['label'].isna()]))[:5]}")
    else:
        m["label"] = m[spec["label"]].astype(str) if spec.get("label") else None
    v = spec.get("validation")
    m["part"] = np.where(m[v["column"]].isin(v["values"]), "val", "train") if v else "train"
    return m[["clip_id", "label", "part"]].sort_values("clip_id").reset_index(drop=True)


def source_name(spec: dict) -> str:
    return spec.get("manifest") or spec["wds"]


def load_audio(a: dict, clip_ids: list[str]) -> tuple[np.ndarray, dict]:
    """[n, d] float32 in the order of clip_ids, plus the encoder's meta/info. Windows are mean-pooled per clip.

    With `source: text` the X side comes from a text store instead (controls such as text-vs-text):
    {source: text, dataset, list, model} loads ~/embeddings/text/<dataset>/<list>/<model>/ and reduces the texts of
    each item (column item_id) as the paper does (normalise each, average, normalise)."""
    if a.get("source") == "text":
        x, texts, info = load_text(a["dataset"], a["list"], a["model"], a.get("layer", "last"))
        groups = texts.groupby(texts["item_id"].astype(str)).indices
        missing = [c for c in clip_ids if c not in groups]
        if missing:
            raise KeyError(f"{len(missing)} items without texts, e.g. {missing[:3]}")
        from unpaired_rosetta.embeddings import reduce_texts
        red = reduce_texts(padded(x, [list(groups[c]) for c in clip_ids])).numpy().astype(np.float32)
        return red, {"source": info["source"], "layer": info["layer"], "meta": {"checkpoint": info["source"]}}
    new = AUDIO_NEW / a["dataset"] / a.get("window", "whole") / a["model"]
    if (new / "meta.json").exists():
        meta = json.loads((new / "meta.json").read_text())
        k = meta["last_layer"] if str(a.get("layer", "last")) == "last" else int(a["layer"])
        x = np.load(new / f"layer_{k:02d}.npy").astype(np.float32)
        keys = pd.read_parquet(new.parent / "windows.parquet")["key"].astype(str).to_numpy()
        source = str(new)
    else:
        old = AUDIO_OLD / a["dataset"] / a.get("old_model", a["model"]) / a.get("variant", "resample")
        if not (old / "info.json").exists():
            raise FileNotFoundError(f"no audio embeddings at {new} or {old}")
        meta = json.loads((old / "info.json").read_text())
        k = meta["last_layer"] if str(a.get("layer", "last")) == "last" else int(a["layer"])
        x = np.load(old / f"layer_{k}.npy").astype(np.float32)
        keys = np.array((old / "ids.txt").read_text().split())
        source = str(old)
    df = pd.DataFrame(x)
    df["key"] = keys
    pooled = df.groupby("key", sort=False).mean()  # one row per clip (no-op for the `whole` window)
    missing = sorted(set(clip_ids) - set(pooled.index))
    if missing:
        raise KeyError(f"{len(missing)} clips without audio embeddings, e.g. {missing[:3]}")
    return pooled.loc[clip_ids].to_numpy(np.float32), {"source": source, "layer": k, "meta": meta}


def load_text(dataset: str, list_name: str, model: str, layer="last") -> tuple[np.ndarray, pd.DataFrame, dict]:
    d = TEXT_LAYERS / dataset / list_name / model
    meta = json.loads((d / "meta.json").read_text())
    k = meta["last_layer"] if str(layer) == "last" else int(layer)
    x = np.load(d / f"layer_{k:02d}.npy").astype(np.float32)
    texts = pd.read_parquet(d.parent / "texts.parquet")
    if len(texts) != len(x):
        raise ValueError(f"{d}: {len(x)} rows but {len(texts)} texts")
    return x, texts, {"source": str(d), "layer": k, "revision": meta.get("revision"), "pooling": meta.get("pooling")}


def item_text_rows(items: pd.DataFrame, texts: pd.DataFrame, corpus: dict) -> list[list[int]]:
    """For every item the rows of `texts` that are its captions (see the module docstring)."""
    T = int(corpus.get("texts_per_item", 1))
    if corpus["assign"] == "by_item":  # texts_per_item 0 = all captions of the item (averaged on load)
        groups = texts.groupby(texts["item_id"].astype(str)).indices
        missing = [c for c in items["clip_id"] if c not in groups]
        if missing:
            raise KeyError(f"{len(missing)} items without captions, e.g. {missing[:3]}")
        return [list(groups[c])[:T] if T > 0 else list(groups[c]) for c in items["clip_id"]]
    if corpus["assign"] != "class_pool":
        raise ValueError(f"unknown assign mode {corpus['assign']!r}")
    rng = np.random.RandomState(int(corpus.get("seed", 0)))
    pools = {c: rng.permutation(np.flatnonzero(texts["label"].astype(str).to_numpy() == c))
             for c in sorted(items["label"].unique())}
    empty = [c for c, p in pools.items() if len(p) == 0]
    if empty:
        raise ValueError(f"no texts for classes {empty}")
    seen, rows = {}, []
    for c in items["label"]:
        j = seen.get(c, 0)
        seen[c] = j + 1
        p = pools[c]
        rows.append([int(p[(j * T + t) % len(p)]) for t in range(T)])
    return rows


def padded(x: np.ndarray, rows: list[list[int]]) -> torch.Tensor:
    """[n, T, d] with NaN padding (the paper's multi-text format); [n, d] if every item has one text."""
    T = max(len(r) for r in rows)
    out = torch.full((len(rows), T, x.shape[1]), float("nan"))
    for i, r in enumerate(rows):
        out[i, :len(r)] = torch.from_numpy(x[r])
    return out[:, 0] if T == 1 else out


# -------------------------------------------------------------------------------------------------------- export
def _save(t: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(t.to(torch.bfloat16).contiguous(), path)  # the paper caches embeddings in bfloat16


def zero_shot_setup(z: dict, cfg: dict, items: pd.DataFrame) -> tuple[pd.DataFrame, str | None, dict | None]:
    """Items, audio dataset and prompt list of one zero-shot spec.

    {items: val}                       the validation items of the training dataset (ESC-50 config)
    {name, manifest|wds: <name>, label | label_from_key, items: all, audio_dataset, prompts: {dataset, list}}
                                       another labelled dataset (ESC-50 / UrbanSound8K for a Clotho run, as CIFAR
                                       and ImageNet-100 are for COCO in the paper)"""
    prompts = z.get("prompts") or cfg["text"].get("prompts")
    if "manifest" in z or "wds" in z:
        zi = load_items(z)
        zi = zi if z.get("items", "all") == "all" else zi[zi.part == z["items"]]
        return zi.reset_index(drop=True), z.get("audio_dataset", source_name(z)), prompts
    zi = items[items.part == "val"] if z.get("items", "val") == "val" else items
    return zi.reset_index(drop=True), None, prompts


def export(cfg: dict, force: bool = False) -> dict:
    """Write all files of the config into the paper's storage format; returns a manifest (also saved as JSON)."""
    root = Path(cfg["storage"]) / "embeddings"
    ds = datasets(cfg)
    items = load_items(cfg["items"])
    parts = {p: items[items.part == p].reset_index(drop=True) for p in ("train", "val")}
    has_labels = items["label"].notna().all()
    zsets = []
    for z in zero_shot_specs(cfg):
        zi, zaudio, prompts = zero_shot_setup(z, cfg, items)
        classes = sorted(zi["label"].unique()) if zi["label"].notna().all() else []
        if classes:
            zsets.append({"spec": z, "items": zi, "audio_ds": zaudio, "prompts": prompts, "classes": classes})
    manifest = {"config": cfg["name"], "n_train": len(parts["train"]), "n_val": len(parts["val"]),
                "val_labels": bool(has_labels),
                "zero_shot": {s["spec"]["dataset"]: {"n": len(s["items"]), "classes": s["classes"],
                                                    "label": s["spec"]["label_name"]} for s in zsets},
                "audio": {}, "text": {}}
    # backwards compatible keys (single zero-shot set)
    if zsets:
        manifest["n_zero_shot"], manifest["classes"] = len(zsets[0]["items"]), zsets[0]["classes"]

    if has_labels:  # label transfer on the validation set
        vcls = {c: i for i, c in enumerate(sorted(items["label"].unique()))}
        torch.save(torch.tensor([vcls[c] for c in parts["val"]["label"]]), _mk(root / ds["val"] / "labels.pt"))
    for zs in zsets:
        idx = {c: i for i, c in enumerate(zs["classes"])}
        torch.save(torch.tensor([idx[c] for c in zs["items"]["label"]]), _mk(root / zs["spec"]["dataset"] / "labels.pt"))
    for a in cfg["audio"]:
        xn = x_name(a)
        jobs = [(ds["train"], parts["train"], a), (ds["val"], parts["val"], a)]
        for zs in zsets:
            za = a if zs["audio_ds"] is None else {**a, "dataset": zs["audio_ds"],
                                                   **a.get("zero_shot_overrides", {}).get(zs["audio_ds"], {})}
            jobs.append((zs["spec"]["dataset"], zs["items"], za))
        for name, df, spec in jobs:
            f = root / name / "audio" / f"{xn}.pt"
            if force or not f.exists():
                x, info = load_audio(spec, df["clip_id"].tolist())
                _save(torch.from_numpy(x), f)
                manifest["audio"].setdefault(xn, {})[name] = {k: info[k] for k in ("source", "layer")} | {
                    "dim": int(x.shape[1]), "checkpoint": info["meta"].get("checkpoint")}
    corpus = cfg["text"]["corpus"]
    manifest["missing_text"] = []
    for model in cfg["text"]["models"]:
        yn = y_name(model, cfg)
        try:
            x, texts, info = load_text(corpus.get("dataset", source_name(cfg["items"])), corpus["list"], model,
                                       cfg["text"].get("layer", "last"))
        except FileNotFoundError:  # not embedded yet: skipped now, added by a later export (runs() follows it)
            print(f"export: no {corpus['list']} embeddings for {model} yet, skipped", flush=True)
            manifest["missing_text"].append(model)
            continue
        rec = {"corpus": info}
        all_rows = item_text_rows(items, texts, corpus)  # one assignment over train + val (class_pool: no reuse)
        for p, name in (("train", ds["train"]), ("val", ds["val"])):
            rows = [all_rows[i] for i in np.flatnonzero(items.part == p)]
            rec[f"unique_texts_{p}"] = len({r for rr in rows for r in rr})
            rec[f"texts_per_item_{p}"] = float(np.mean([len(r) for r in rows]))
            f = root / name / "language" / f"{yn}.pt"
            if force or not f.exists():
                _save(padded(x, rows), f)
        for zs in zsets:
            pr = zs["prompts"]
            px, ptexts, pinfo = load_text(pr.get("dataset", zs["audio_ds"] or source_name(cfg["items"])), pr["list"],
                                          model, cfg["text"].get("layer", "last"))
            prow = [list(np.flatnonzero(ptexts["label"].astype(str).to_numpy() == c)) for c in zs["classes"]]
            if min(len(r) for r in prow) == 0:
                raise ValueError(f"prompt list {pr['list']} lacks classes")
            _save(padded(px, prow), root / zs["spec"]["dataset"] / PROMPT_FOLDER / f"{yn}.pt")  # averaged on load
            rec[f"prompts_{zs['spec']['label_name']}"] = pinfo | {"per_class": [len(r) for r in prow][:3]}
        manifest["text"][yn] = rec
    out = Path(cfg["storage"]) / f"{cfg['name']}_export.json"
    if out.exists():  # keep the audio records of files written by an earlier export (skipped this time)
        old = json.loads(out.read_text()).get("audio", {})
        for k, v in old.items():
            if isinstance(v, dict):
                manifest["audio"].setdefault(k, {}).update({n: r for n, r in v.items()
                                                            if n not in manifest["audio"].get(k, {})})
    out.write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


def _mk(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------------------------------------- runs
def _install_methods() -> None:
    """`experiments.methods` imports every baseline of the paper at import time, incl. SCOT+ (`scotplus`, not
    installed, only for single-cell data). Register a module with the same `build_aligner` whose baselines are
    imported lazily, before `experiments.alignment` imports it. The vendored code stays unmodified."""
    if "experiments.methods" in sys.modules:
        return
    import experiments  # noqa: F401

    def gpu():
        return "cuda" if torch.cuda.is_available() else "cpu"

    def build_aligner(method: str, num_workers: int = 1, num_threads: int = 1):
        from unpaired_rosetta.wasserstein_procrustes import WassersteinProcrustes
        if method == "ours":
            return WassersteinProcrustes(num_workers=num_workers, num_threads=num_threads)
        from importlib import import_module
        table = {"mini-vec2vec": ("mini_vec2vec", "MiniVec2Vec", {}), "vec2vec": ("vec2vec", "Vec2Vec", "gpu"),
                 "linear": ("linear", "LinearMap", {}), "orthogonal": ("orthogonal", "OrthogonalMap", {}),
                 "ASIF": ("asif", "ASIF", {}), "LocalCKA": ("local_cka", "LocalCKA", {}),
                 "SUE": ("sue", "SUE", "gpu"), "STRUCTURE": ("structure", "STRUCTURE", "gpu"),
                 "SOTAlign": ("sotalign", "SOTAlign", "gpu")}
        if method not in table:
            raise ValueError(f"unknown method {method!r}")
        mod, cls, kw = table[method]
        c = getattr(import_module(f"unpaired_rosetta.baselines.{mod}"), cls)
        return c(device=gpu()) if kw == "gpu" else c()

    m = types.ModuleType("experiments.methods")
    m.build_aligner = build_aligner
    sys.modules["experiments.methods"] = m


def _alignment():
    _install_methods()
    import experiments.alignment as alignment
    alignment.CLASS_PROMPT_FOLDERS = {**alignment.CLASS_PROMPT_FOLDERS}
    return alignment


def runs(cfg: dict, which: tuple[str, ...] = ("unpaired", "few_pair", "supervised")) -> list:
    """The paper's AlignmentRun configurations for this config."""
    from unpaired_rosetta.randomness import derive_seeds
    alignment = _alignment()
    ds = datasets(cfg)
    ex = cfg["experiments"]
    seeds = derive_seeds(42, int(ex.get("seeds", 5)))  # the paper's seeds
    exp = json.loads((Path(cfg["storage"]) / f"{cfg['name']}_export.json").read_text())
    n_train = int(exp["n_train"])
    present = set(exp.get("text", {}))  # only text models the last export wrote
    classification = tuple(exp["zero_shot"]) if "zero_shot" in exp else ((ds["zs"],) if exp.get("classes") else ())
    labels = "labels.pt" if exp.get("val_labels", True) else None

    def run(xn, yn, seed, method, p=0):
        return alignment.AlignmentRun(ds["train"], xn, yn, seed, method, modality_x="audio", num_pairs=p,
                                      validation=ds["val"], classification=classification, labels=labels)

    out = []
    xs = [x_name(a) for a in cfg["audio"]]
    if "unpaired" in which:
        for xn in xs:
            for model in cfg["text"]["models"]:
                if y_name(model, cfg) not in present:
                    continue
                for method in ex["unpaired"]["methods"]:
                    out += [run(xn, y_name(model, cfg), s, method) for s in seeds]
    if "few_pair" in which and ex.get("few_pair"):
        fp = ex["few_pair"]
        for xn in xs:
            for model in fp.get("models", cfg["text"]["models"][:1]):
                if y_name(model, cfg) not in present:
                    continue
                for method in fp["methods"]:
                    out += [run(xn, y_name(model, cfg), s, method, p) for p in fp["num_pairs"] if p <= n_train
                            for s in seeds]
    if "supervised" in which and ex.get("supervised"):
        for xn in xs:
            for model in cfg["text"]["models"]:
                if y_name(model, cfg) not in present:
                    continue
                for method in ex["supervised"]["methods"]:
                    out += [run(xn, y_name(model, cfg), s, method, n_train) for s in seeds]
    return out


def run_key(run) -> str:
    d = asdict(run)
    return "|".join(str(d[k]) for k in ("dataset", "model_x", "model_y", "method", "num_pairs", "seed"))


def run_one(cfg: dict, run, num_workers: int = 1, num_threads: int = 1) -> dict:
    """Fit and evaluate one run. `run` is an AlignmentRun or its asdict() (picklable without the vendored code)."""
    os.environ["UNPAIRED_ROSETTA_ROOT"] = cfg["storage"]
    alignment = _alignment()
    if isinstance(run, dict):
        run = alignment.AlignmentRun(**{**run, "classification": tuple(run["classification"])})
    for z in zero_shot_specs(cfg):
        alignment.CLASS_PROMPT_FOLDERS[z["dataset"]] = PROMPT_FOLDER
    _, metrics = alignment.run_alignment(run, num_workers=num_workers, num_threads=num_threads)
    return asdict(run) | {"classification": list(run.classification)} | metrics


# ------------------------------------------------------------------------------------------------------ geometry
def geometry(cfg: dict) -> list[dict]:
    """CKA, mutual k-NN (k = 10), TSI, QSI on the paired validation set, each side centred (paper App. B)."""
    os.environ["UNPAIRED_ROSETTA_ROOT"] = cfg["storage"]
    from unpaired_rosetta.embeddings import embedding_path, load_rows
    from unpaired_rosetta.geometry import geometry_scores
    val = datasets(cfg)["val"]
    out = []
    for a in cfg["audio"]:
        x = load_rows(embedding_path(val, "audio", x_name(a))).double()
        for model in cfg["text"]["models"]:
            if not embedding_path(val, "language", y_name(model, cfg)).exists():
                continue
            y = load_rows(embedding_path(val, "language", y_name(model, cfg))).double()
            scores = geometry_scores(x - x.mean(0), y - y.mean(0), torch.Generator().manual_seed(42))
            # diagnostic beyond the paper (uses labels): the same scores on the class means of the validation set,
            # i.e. shared class structure without the within-class variation of clips and pseudo-captions
            lab_f = Path(cfg["storage"]) / "embeddings" / val / "labels.pt"
            if not lab_f.exists():
                out.append({"model_x": x_name(a), "model_y": y_name(model, cfg), "n": int(x.shape[0]), **scores})
                continue
            lab = torch.load(lab_f)
            cs = lab.unique()
            cx = torch.stack([x[lab == c].mean(0) for c in cs])
            cy = torch.stack([y[lab == c].mean(0) for c in cs])
            cx, cy = cx - cx.mean(0), cy - cy.mean(0)
            from unpaired_rosetta.geometry import cka, mutual_knn
            k = max(1, min(10, len(cs) // 10))
            out.append({"model_x": x_name(a), "model_y": y_name(model, cfg), "n": int(x.shape[0]), **scores,
                        "class_means_cka": cka(cx, cy), "class_means_mutual_knn": mutual_knn(cx, cy, num_neighbors=k),
                        "class_means_k": k, "n_classes": int(len(cs))})
    return out


def reference_levels(cfg: dict) -> dict:
    """Chance and class-level reference values of the metrics on this validation set."""
    root = Path(cfg["storage"]) / "embeddings"
    f = root / datasets(cfg)["val"] / "labels.pt"
    if not f.exists():
        return {"foscttm_chance": 0.5}
    labels = torch.load(f).numpy()
    n = len(labels)
    counts = np.bincount(labels)
    same = counts[labels] - 1  # other items of the same class
    n_classes = int((counts > 0).sum())
    return {"foscttm_chance": 0.5,
            "foscttm_class_oracle": float(np.mean(same / 2) / (n - 1)),  # right class, random order within it
            "zero_shot_top1_chance": 1 / n_classes, "zero_shot_top5_chance": min(5, n_classes) / n_classes,
            "label_transfer_chance": float(((counts / n) ** 2).sum())}
