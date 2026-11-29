"""CPU tests for the animal-sound score (audio_pipeline/animal.py)."""

import numpy as np
import pandas as pd

from audio_pipeline import animal


def _setup(seed=0, d=16):
    rng = np.random.default_rng(seed)
    text = rng.normal(size=(6, d))
    is_animal = np.array([True, True, True, False, False, False])
    return rng, text, is_animal


def test_score_separates_and_is_balanced():
    rng, text, is_animal = _setup()
    t = text / np.linalg.norm(text, axis=1, keepdims=True)
    animal_like = t[is_animal].mean(0) + 0.01 * rng.normal(size=t.shape[1])
    noise_like = t[~is_animal].mean(0) + 0.01 * rng.normal(size=t.shape[1])
    out = animal.score(np.stack([animal_like, noise_like]), text, is_animal, logit_scale=100.0,
                       texts=[f"c{i}" for i in range(6)])
    assert list(out.columns) == ["animal_sim", "noise_sim", "p_animal", "p_animal_std", "top_caption"]
    assert out.p_animal[0] > 0.95 and out.p_animal[1] < 0.05
    assert out.animal_sim[0] > out.noise_sim[0] and out.animal_sim[1] < out.noise_sim[1]
    assert out.top_caption[0] in {"c0", "c1", "c2"} and out.top_caption[1] in {"c3", "c4", "c5"}
    assert (out.p_animal_std >= 0).all()


def test_equal_scores_give_half_and_zero_std():
    # audio orthogonal to every caption -> all cosines 0 -> p = 1/2 regardless of class sizes, no caption matters
    text = np.eye(8)[:5]
    is_animal = np.array([True, True, False, False, False])
    out = animal.score(np.eye(8)[[7]], text, is_animal)
    assert np.isclose(out.p_animal[0], 0.5) and np.isclose(out.p_animal_std[0], 0.0, atol=1e-7)


def test_matches_reference_and_jackknife():
    rng, text, is_animal = _setup(seed=1)
    audio = rng.normal(size=(5, 16))
    s = 20.0
    out = animal.score(audio, text, is_animal, logit_scale=s)
    a = audio / np.linalg.norm(audio, axis=1, keepdims=True)
    t = text / np.linalg.norm(text, axis=1, keepdims=True)
    cos = a @ t.T

    def p_of(mask):
        e = np.exp(s * cos)
        A = e[:, is_animal & mask].mean(1)
        N = e[:, ~is_animal & mask].mean(1)
        return A / (A + N)

    np.testing.assert_allclose(out.p_animal, p_of(np.ones(6, bool)), rtol=1e-5)
    pj = np.stack([p_of(np.arange(6) != j) for j in range(6)], 1)
    ref_std = np.sqrt(5 / 6 * ((pj - pj.mean(1, keepdims=True)) ** 2).sum(1))
    np.testing.assert_allclose(out.p_animal_std, ref_std, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(out.animal_sim, cos[:, is_animal].mean(1), rtol=1e-5)


def test_caption_file_and_hash():
    caps = animal.load_captions()
    texts, is_animal = animal.caption_list(caps)
    assert caps["version"] >= 1 and len(caps["hash"]) == 12
    assert is_animal.sum() >= 5 and (~is_animal).sum() >= 5 and len(set(texts)) == len(texts)


def test_annotate_roundtrip(tmp_path, monkeypatch):
    from audio_pipeline import emb_store as es

    monkeypatch.setattr(es, "STORE", tmp_path)
    md = es.model_dir("ds", "1s", "clap2_large")
    md.mkdir(parents=True)
    pd.DataFrame({"row": np.arange(4)}).to_parquet(es.window_dir("ds", "1s") / "windows.parquet")
    rng, text, is_animal = _setup(seed=2)
    np.save(md / "layer_03.npy", rng.normal(size=(4, 16)).astype(np.float16))
    (md / "meta.json").write_text('{"final_key": 3, "last_layer": 3, "default_layer": 3}')
    caps = dict(animal.load_captions(), animal=["a1", "a2", "a3"], non_animal=["n1", "n2", "n3"])
    assert animal.ready("ds", "1s") and not animal.is_done("ds", "1s")
    animal.annotate("ds", "1s", caps, text, 50.0, {"encoder": "fake"})
    assert animal.is_done("ds", "1s")
    df = pd.read_parquet(animal.ann_paths("ds", "1s")[0])
    assert list(df.row) == [0, 1, 2, 3] and df.p_animal.between(0, 1).all()
