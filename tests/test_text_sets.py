"""CPU-only tests for the text side: configs, text sets, embed script (fake encoder), CLAP audio helpers."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from hackatum import cache, text_sets
from hackatum.paths import REPO_ROOT

DATASETS = ("esc50", "zebra_finch", "meerkat", "watkins", "animal_sounds", "animal_mix", "inat_mini")


def _load_script():
    spec = importlib.util.spec_from_file_location("embed_text", REPO_ROOT / "scripts" / "embed_text.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeEncoder:
    name = "fake"
    info = {"encoder": "fake", "checkpoint": "none"}

    def embed(self, texts):
        rng = np.random.default_rng(len(texts))
        x = rng.normal(size=(len(texts), 8)).astype(np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_class_has_descriptions_and_names(dataset):
    level, classes = text_sets.class_names(dataset, all_classes=True)
    assert level in ("species", "call_type")
    df = text_sets.build(dataset, "descriptions_v1", all_classes=True)
    counts = df.groupby("label").size()
    assert set(counts.index) == set(classes)
    assert counts.min() >= 5 and counts.max() <= 10
    for c in classes.values():
        assert c["name"] and c["prompt"]


def test_raw_codes():
    _, zf = text_sets.class_names("zebra_finch")
    assert set(zf) == {"Ag", "Be", "DC", "Di", "LT", "Ne", "So", "Te", "Th", "Tu", "Wh"}
    _, mk = text_sets.class_names("meerkat")
    assert set(mk) == {"cc", "sn", "al", "agg", "mo", "ld", "soc"}  # exactly the manifest codes
    _, mk_all = text_sets.class_names("meerkat", all_classes=True)
    assert {"synch", "beep", "oth", "eating"} <= set(mk_all)
    _, esc = text_sets.class_names("esc50")
    assert len(esc) == 50 and "chirping_birds" in esc


@pytest.mark.parametrize("dataset", DATASETS)
def test_text_sets_structure(dataset):
    d = text_sets.build(dataset, "descriptions_v1")
    t = text_sets.build(dataset, "templates_v1")
    c = text_sets.build(dataset, "combined_v1")
    assert list(c.columns) == text_sets.COLUMNS
    assert len(c) == len(d) + len(t)
    assert c["text_id"].is_unique
    assert (d["template"] == "").all() and (t["template"].str.contains("{X}", regex=False)).all()
    assert not t["text"].str.contains("{X}", regex=False).any()
    n_cls = t["label"].nunique()
    assert len(t) == n_cls * t["template"].nunique()
    assert 15 <= t["template"].nunique() <= 30


def test_unknown_text_set():
    with pytest.raises(ValueError):
        text_sets.build("esc50", "nope")


def test_embed_script_with_fake_encoder(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "EMBEDDINGS", tmp_path)
    script = _load_script()
    summary = script.run(["zebra_finch"], ["fake"], ["combined_v1"], device="cpu",
                         load=lambda name, device: FakeEncoder(), save=cache.save_text)
    assert summary[0][3] == len(text_sets.build("zebra_finch", "combined_v1"))
    emb, texts, info = cache.load_text("zebra_finch", "fake", "combined_v1")
    assert emb.shape == (len(texts), 8)
    assert list(texts.columns) == ["text_id", "text", "label_level", "label", "template"]
    assert info["text_set"] == "combined_v1" and info["dim"] == 8
    assert set(texts["label_level"]) == {"call_type"}


def test_text_registry_names():
    from hackatum.encoders import text as reg
    for n in ("qwen3-emb-4b", "qwen3-emb-0.6b", "clap_htsat_unfused", "larger_clap_general", "clap2_small"):
        assert n in reg.REGISTRY
    with pytest.raises(KeyError):
        reg.load("nope", device="cpu")


def test_clap_audio_registry_and_pooling():
    from hackatum.encoders.audio import clap
    assert set(clap.NAMES) == {"clap_htsat_unfused", "larger_clap_general", "clap2_xs", "clap2_small", "clap2_large",
                               "biolingual"}
    # masked mean pooling ignores padded tokens
    h = np.zeros((2, 4, 3), np.float32)
    h[0, :2] = 1.0
    h[0, 2:] = 100.0  # padding
    h[1] = 2.0
    mask = np.array([[1, 1, 0, 0], [1, 1, 1, 1]], bool)
    out = clap.masked_mean(h, mask)
    np.testing.assert_allclose(out, [[1, 1, 1], [2, 2, 2]])
    np.testing.assert_allclose(clap.masked_mean(h, None)[1], [2, 2, 2])


@pytest.mark.parametrize("dataset", DATASETS)
def test_classes_match_manifest_if_present(dataset):
    from hackatum.paths import MANIFESTS
    p = MANIFESTS / f"{dataset}.parquet"
    if not p.exists():
        pytest.skip("manifest not available")
    level, classes = text_sets.class_names(dataset)
    codes = set(pd.read_parquet(p, columns=[level])[level]) - {""}
    assert codes == set(classes)


@pytest.mark.parametrize("dataset", ("esc50", "zebra_finch", "meerkat", "watkins", "animal_sounds", "animal_mix"))
def test_v2_text_sets(dataset):
    level, classes = text_sets.class_names(dataset)
    ac = text_sets.build(dataset, "acoustic_v2")
    ctx = text_sets.build(dataset, "context_v2")
    names = text_sets.build(dataset, "names_v2")
    rich = text_sets.build(dataset, "rich_v2")
    d1 = text_sets.build(dataset, "descriptions_v1")
    for df, lo, hi in ((ac, 8, 10), (ctx, 8, 10), (names, 4, 6)):
        assert list(df.columns) == text_sets.COLUMNS
        counts = df.groupby("label").size()
        assert set(counts.index) == set(classes)  # same raw codes as the v1 sets
        assert counts.min() >= lo and counts.max() <= hi
        assert set(df["label_level"]) == {level} and (df["template"] == "").all()
        assert not df["text"].duplicated().any()
    for code, c in classes.items():  # names_v2 starts with the bare class name
        assert names[names["label"] == code]["text"].iloc[0] == c["name"]
    assert len(rich) == len(ac) + len(ctx) + len(d1) and rich["text_id"].is_unique
    assert set(rich["text"]) == set(ac["text"]) | set(ctx["text"]) | set(d1["text"])
    assert list(dict.fromkeys(ac["label"])) == list(dict.fromkeys(d1["label"]))


def test_text_separability_script():
    spec = importlib.util.spec_from_file_location("text_separability", REPO_ROOT / "scripts" / "text_separability.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    emb = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], np.float32)
    assert mod.loo_nn_accuracy(emb, ["a", "a", "b", "b"]) == 1.0
    assert mod.loo_nn_accuracy(emb, ["a", "b", "a", "b"]) == 0.0


V3_DATASETS = ("esc50", "zebra_finch", "meerkat", "watkins", "animal_sounds", "animal_mix")


@pytest.mark.parametrize("dataset", V3_DATASETS)
def test_llm_v3_text_sets(dataset):
    if not (text_sets.CONFIGS / "descriptions_v3" / f"{dataset}.yaml").exists():
        pytest.skip("no descriptions_v3 file")
    from hackatum import llm_descriptions as L
    _, classes = text_sets.class_names(dataset)
    llm = text_sets.build(dataset, "llm_v3")
    counts = llm.groupby("label").size()
    assert set(counts.index) == set(classes) and counts.min() >= 10 and counts.max() <= 30
    assert not llm["text"].duplicated().any() and (llm["template"] == "").all()
    stems = L.forbidden_stems()  # generic animal / source words never occur
    assert all(L.is_clean(t, stems) for t in llm["text"])
    rich = text_sets.build(dataset, "llm_rich_v3")
    assert len(rich) == len(llm) + len(text_sets.build(dataset, "rich_v2")) and rich["text_id"].is_unique
    meta = text_sets._yaml(text_sets.CONFIGS / "descriptions_v3" / f"{dataset}.yaml")["meta"]
    assert meta.get("model") or meta.get("pooled_from")


def test_llm_description_helpers():
    from hackatum import llm_descriptions as L
    raw = "<think>x</think>\n1. A loud, harsh burst of broadband noise with abrupt onset\n- \"Short tonal notes rising in pitch, repeated.\"\nHere are:\nok"
    lines = L.parse_lines(raw)
    assert lines == ["A loud, harsh burst of broadband noise with abrupt onset.", "Short tonal notes rising in pitch, repeated."]
    stems = L.forbidden_stems("giant otter growl")
    assert not L.is_clean("A low growling rumble.", stems) and not L.is_clean("Dolphins whistle.", stems)
    assert L.is_clean("A low rumbling tone, long and rough.", stems)
    assert "call" not in L.name_words("meerkat alarm call")
    assert L.dedupe(["A low soft tone.", "a low soft tone", "A high harsh buzz."]) == ["A low soft tone.", "A high harsh buzz."]
    p = L.user_prompt("dog barking", ["note one"], ["dog"], 15)
    assert "dog barking" in p and "- note one" in p and "15" in p


def test_animal_mix_v2_in_sync():
    spec = importlib.util.spec_from_file_location("mk", REPO_ROOT / "scripts" / "make_animal_mix_configs.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    from hackatum.datasets import animal_mix
    assert (text_sets.CONFIGS / "descriptions_v2" / "animal_mix.yaml").read_text() == mk.v2_text(animal_mix.v2_config())
    p3 = text_sets.CONFIGS / "descriptions_v3" / "animal_mix.yaml"
    if p3.exists():
        assert p3.read_text() == mk.v3_text(*animal_mix.v3_config())
