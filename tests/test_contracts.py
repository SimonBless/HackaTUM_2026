import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def tmp_storage(tmp_path, monkeypatch):
    import hackatum.cache as cache
    import hackatum.manifest as manifest
    import hackatum.results as results

    monkeypatch.setattr(manifest, "MANIFESTS", tmp_path / "manifests")
    monkeypatch.setattr(cache, "EMBEDDINGS", tmp_path / "emb")
    monkeypatch.setattr(results, "RESULTS", tmp_path / "results")


def _manifest(n=3):
    return pd.DataFrame(
        {
            "clip_id": [f"c{i}" for i in range(n)],
            "dataset": "toy",
            "audio_path": [f"/x/c{i}.wav" for i in range(n)],
            "sample_rate": 16000,
            "duration_s": 1.0,
            "source": "toy",
            "species": ["a", "b", None][:n],
            "call_type": "",
            "caller_id": "",
            "split": "fit",
        }
    )


def test_manifest_roundtrip():
    from hackatum import manifest

    manifest.save(_manifest(), "toy")
    df = manifest.load("toy")
    assert list(df["species"]) == ["a", "b", ""]


def test_manifest_rejects_duplicates_and_bad_split():
    from hackatum import manifest

    df = _manifest()
    with pytest.raises(ValueError):
        manifest.validate(pd.concat([df, df]))
    df.loc[0, "split"] = "train"
    with pytest.raises(ValueError):
        manifest.validate(df)


def test_audio_cache_roundtrip():
    from hackatum import cache

    layers = {1: np.ones((3, 4)), 12: np.zeros((3, 4))}
    cache.save_audio("toy", "enc", "resample", layers, ["c0", "c1", "c2"], {"checkpoint": "x"})
    x, ids, info = cache.load_audio("toy", "enc")
    assert x.shape == (3, 4) and ids == ["c0", "c1", "c2"] and info["last_layer"] == 12
    assert cache.load_audio("toy", "enc", layer=1)[0].sum() == 12


def test_text_cache_roundtrip():
    from hackatum import cache

    texts = pd.DataFrame({"text_id": ["t0"], "text": ["a dog barking"], "label_level": ["species"],
                          "label": ["dog"], "template": ["a {X} barking"]})
    cache.save_text("toy", "enc", "v1", np.ones((1, 4)), texts, {})
    emb, t, _ = cache.load_text("toy", "enc", "v1")
    assert emb.shape == (1, 4) and t["text"][0] == "a dog barking"


def test_results_roundtrip():
    from hackatum import results

    results.save({"run_id": results.new_run_id("toy"), "metrics": {}})
    assert len(results.load_all()) == 1
