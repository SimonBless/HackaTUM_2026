"""`animal_mix`: one pooled many-class animal problem, derived from the other manifests (writes no audio).

More classes give the unpaired class matching more constraints than the 7-11 classes of a single dataset.

Sources (label level -> classes):

| origin        | level     | classes                                                                       |
|---------------|-----------|-------------------------------------------------------------------------------|
| esc50         | species   | the 12 animal categories (10 vocal + insects, crickets), 40 clips each        |
| watkins       | species   | all 31 marine mammal species                                                  |
| zebra_finch   | call_type | all 11 call types                                                             |
| meerkat       | call_type | the 7 vocal call types (labelled clips only)                                  |
| animal_sounds | call_type | dog bark contexts (3), giant otter call types, macaque coo                    |

Not pooled: the Orcasound `call` / `no_call` clips of animal_sounds (`call` would duplicate the Watkins killer
whale class, `no_call` is not an animal) and the two giant otter call types with fewer than MIN_PER_CLASS = 10
clips ("hum short", "underwater call"; listed explicitly in SOURCES so configs and manifest agree).

- species = the class string "<animal> <call/sound>". It is the class `prompt` of the origin dataset in
  configs/class_names.yaml (e.g. "dog barking", "sperm whale clicking", "zebra finch distance call",
  "meerkat alarm call", "giant otter growl"). call_type / caller_id are empty: the pooled problem has one label
  level. The origin labels are kept in `origin_dataset`, `origin_level`, `origin_label`, `origin_clip_id`.
- clip_id = "<origin_dataset>__<origin clip_id>"; audio_path points at the origin's clip (nothing is copied), so
  cached embeddings of the origin datasets can be re-used row by row (`hackatum.pool`).
- Balance: at most PER_CLASS = 100 clips per class (seeded sample, seed 0), drawn from the origin's fit and
  heldout clips in the origin's proportion.
- split is inherited from the origin manifest, so a clip is never `fit` here and `heldout` there.

`text_config()` derives the class names and descriptions from the origin configs;
`scripts/make_animal_mix_configs.py` writes them to configs/ (a test checks they are in sync). `v2_config()` /
`v3_config()` pool the origins' descriptions_v2 / descriptions_v3 texts the same way.
"""

from pathlib import Path

import pandas as pd

from hackatum import manifest, text_sets
from hackatum.datasets.common import SEED

NAME = "animal_mix"
PER_CLASS = 100
MIN_PER_CLASS = 10
ESC50_ANIMALS = ("dog", "rooster", "pig", "cow", "frog", "cat", "hen", "sheep", "crow", "chirping_birds",
                 "insects", "crickets")
# origin dataset -> (label level, codes to keep or None for all, codes to drop)
SOURCES = {
    "esc50": ("species", ESC50_ANIMALS, ()),
    "watkins": ("species", None, ()),
    "zebra_finch": ("call_type", None, ()),
    "meerkat": ("call_type", None, ()),
    "animal_sounds": ("call_type", None, ("call", "no_call", "hum short", "underwater call")),
}


def class_strings(origin: str, configs: Path = text_sets.CONFIGS) -> dict[str, str]:
    """{origin code: pooled class string} for one origin dataset."""
    level, keep, drop = SOURCES[origin]
    cfg_level, classes = text_sets.class_names(origin, configs)
    if cfg_level != level:
        raise ValueError(f"{origin}: level {cfg_level!r} in class_names.yaml, expected {level!r}")
    return {code: c["prompt"] for code, c in classes.items() if (keep is None or code in keep) and code not in drop}


def select(manifests: dict[str, pd.DataFrame], configs: Path = text_sets.CONFIGS, per_class: int = PER_CLASS,
           min_per_class: int = MIN_PER_CLASS, seed: int = SEED) -> pd.DataFrame:
    """Pool origin manifests ({origin: DataFrame}) into the animal_mix manifest."""
    parts = []
    for origin, (level, _, _) in SOURCES.items():
        if origin not in manifests:
            continue
        cls = class_strings(origin, configs)
        m = manifests[origin]
        m = m[m[level].isin(cls) & m["split"].isin(["fit", "heldout"])]
        for code, g in m.groupby(level, sort=True):
            if len(g) < min_per_class:
                continue
            if len(g) > per_class:
                n_held = int(round(per_class * (g["split"] == "heldout").mean()))
                g = pd.concat([
                    g[g["split"] == "heldout"].sort_values("clip_id").sample(n=n_held, random_state=seed),
                    g[g["split"] == "fit"].sort_values("clip_id").sample(n=per_class - n_held, random_state=seed),
                ])
            parts.append(pd.DataFrame(dict(
                clip_id=origin + "__" + g["clip_id"], dataset=NAME, audio_path=g["audio_path"],
                sample_rate=g["sample_rate"], duration_s=g["duration_s"], source=g["source"], species=cls[code],
                call_type="", caller_id="", split=g["split"], origin_dataset=origin, origin_level=level,
                origin_label=code, origin_clip_id=g["clip_id"],
            )))
    df = pd.concat(parts, ignore_index=True)
    dup = df.groupby("species")["origin_dataset"].nunique()
    if (dup > 1).any():
        raise ValueError(f"class strings used by several origins: {dup[dup > 1].index.tolist()}")
    return df.sort_values("clip_id").reset_index(drop=True)


def build(configs: Path = text_sets.CONFIGS) -> pd.DataFrame:
    return select({origin: manifest.load(origin) for origin in SOURCES}, configs)


def text_config(configs: Path = text_sets.CONFIGS) -> tuple[dict, dict]:
    """(classes, descriptions) for animal_mix, derived from the origin configs.

    classes: {class string: {name, prompt, origin}}; descriptions: {class string: [texts]} (the origin's
    descriptions, unchanged).
    """
    classes, descs = {}, {}
    for origin in SOURCES:
        src_descs = {str(k): v for k, v in text_sets._yaml(configs / "descriptions" / f"{origin}.yaml").items()}
        for code, cls in class_strings(origin, configs).items():
            if cls in classes:
                raise ValueError(f"class string {cls!r} used twice")
            classes[cls] = dict(name=cls, prompt=cls, origin=f"{origin}/{code}")
            descs[cls] = list(src_descs[code])
    return classes, descs


def v2_config(configs: Path = text_sets.CONFIGS) -> dict:
    """{class string: {acoustic, context, names}} pooled from the origins' configs/descriptions_v2 files.

    acoustic / context: the origin's texts unchanged. names: the pooled class string first, then the origin's
    names (minus duplicates), at most 6. A text that already belongs to an earlier class of the same kind is
    dropped, so every text point has exactly one class.
    """
    out, seen = {}, {"acoustic": set(), "context": set(), "names": set()}
    for origin in SOURCES:
        src = {str(k): v for k, v in text_sets._yaml(configs / "descriptions_v2" / f"{origin}.yaml").items()}
        for code, cls in class_strings(origin, configs).items():
            entry = {}
            for kind in ("acoustic", "context", "names"):
                texts = ([cls] if kind == "names" else []) + [str(t).strip() for t in src[code][kind]]
                keep = []
                for t in texts:
                    if t not in seen[kind] and t not in keep:
                        keep.append(t)
                entry[kind] = keep[:6] if kind == "names" else keep
                seen[kind].update(entry[kind])
            out[cls] = entry
    return out


def v3_config(configs: Path = text_sets.CONFIGS) -> tuple[dict, dict]:
    """(meta, {class string: [texts]}) pooled from the origins' configs/descriptions_v3 (LLM) files; cross-class
    duplicates are dropped; meta records each origin's generation meta."""
    meta, texts, seen = {"pooled_from": {}}, {}, set()
    for origin in SOURCES:
        cfg = text_sets._yaml(configs / "descriptions_v3" / f"{origin}.yaml")
        meta["pooled_from"][origin] = {k: cfg["meta"].get(k) for k in ("model", "quantization", "seed", "generated")}
        src = {str(k): v for k, v in cfg["texts"].items()}
        for code, cls in class_strings(origin, configs).items():
            texts[cls] = [t for t in dict.fromkeys(str(x).strip() for x in src[code]) if t not in seen]
            seen.update(texts[cls])
    return meta, texts
