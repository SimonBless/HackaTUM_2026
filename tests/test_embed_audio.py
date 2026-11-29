"""CPU-only tests for the audio encoder registry and the embedding CLI (fake encoder, no checkpoints)."""

import json

import numpy as np
import pandas as pd
import pytest

from hackatum import cache, manifest
from hackatum.embed_audio import embed_dataset, parse_variant
from hackatum.encoders import audio as audio_encoders
from hackatum.encoders.audio._common import group_by_length, kaldi_num_frames

sf = pytest.importorskip("soundfile")


def test_registry_names():
    assert audio_encoders.module_path("beats") == "hackatum.encoders.audio.beats"
    assert audio_encoders.module_path("animal2vec") == "hackatum.encoders.audio.animal2vec"
    assert audio_encoders.module_path("clap_htsat") == "hackatum.encoders.audio.clap"
    assert audio_encoders.module_path("clap2_large") == "hackatum.encoders.audio.clap"
    assert audio_encoders.module_path("larger_clap_general") == "hackatum.encoders.audio.clap"
    with pytest.raises(KeyError):
        audio_encoders.module_path("nope")


def test_fake_encoder_protocol():
    enc = audio_encoders.load("fake", device="cpu")
    out = enc.embed([np.zeros(100, np.float32), np.ones(300, np.float32)])
    assert set(out) == set(range(enc.num_layers + 1))
    assert all(v.shape[0] == 2 for v in out.values())
    assert {"checkpoint", "sha256", "provenance", "pooling"} <= set(enc.info)


def test_helpers():
    assert group_by_length([np.zeros(3), np.zeros(5), np.zeros(3), np.zeros(3)], 2) == [[0, 2], [3], [1]]
    assert kaldi_num_frames(16000, 16000) == 98  # BEATs: 1 s -> 98 frames
    assert kaldi_num_frames(5 * 32000, 32000) == 498  # BirdMAE: 5 s -> 498 frames
    assert kaldi_num_frames(100, 16000) == 0
    assert parse_variant("resample") == 1.0
    assert parse_variant("timeexp8") == 8.0
    with pytest.raises(ValueError):
        parse_variant("stretch")


def _synthetic_dataset(tmp_path, n=7):
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        sr = [8000, 16000, 44100][i % 3]
        dur = [0.3, 1.0, 0.5, 2.0][i % 4]
        t = np.arange(int(sr * dur)) / sr
        w = (0.3 * np.sin(2 * np.pi * (300 + 200 * i) * t) + 0.01 * rng.standard_normal(t.size)).astype(np.float32)
        p = tmp_path / f"c{i}.wav"
        sf.write(p, w, sr)
        rows.append(dict(clip_id=f"c{i}", dataset="synth", audio_path=str(p), sample_rate=sr, duration_s=dur,
                         source="synthetic", species=f"s{i % 2}", call_type="", caller_id="", split="fit"))
    return pd.DataFrame(rows)


def test_embed_dataset_row_order(tmp_path):
    df = _synthetic_dataset(tmp_path)
    enc = audio_encoders.load("fake", device="cpu")
    batched = embed_dataset(df, enc, batch_size=3)
    from hackatum.embed_audio import load_clip

    for i, p in enumerate(df["audio_path"]):
        single = enc.embed([load_clip(p, enc.sample_rate)])
        for k in batched:
            np.testing.assert_allclose(batched[k][i], single[k][0], rtol=1e-2, atol=1e-3)


def test_cli_writes_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(manifest, "MANIFESTS", tmp_path / "manifests")
    monkeypatch.setattr(cache, "EMBEDDINGS", tmp_path / "emb")
    manifest.save(_synthetic_dataset(tmp_path), "synth")

    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "embed_audio.py"
    spec = importlib.util.spec_from_file_location("embed_audio_script", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--dataset", "synth", "--encoder", "fake", "--device", "cpu", "--limit", "5", "--batch-size", "2"])

    x, ids, info = cache.load_audio("synth", "fake")
    assert ids == [f"c{i}" for i in range(5)]
    assert x.shape == (5, 8) and np.isfinite(x).all()
    assert info["last_layer"] == 2 and info["layers"] == [0, 1, 2]
    assert info["normalised"] is False and info["n_clips"] == 5
    x0, _, _ = cache.load_audio("synth", "fake", layer=0)
    assert x0.shape == (5, 8)
    d = cache.audio_dir("synth", "fake", "resample")
    assert json.loads((d / "info.json").read_text())["dataset"] == "synth"
