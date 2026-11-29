import io
import json
import tarfile

import numpy as np
import soundfile as sf

from audio_pipeline import wds


def _wav(x, sr, subtype):
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype=subtype)
    return buf.getvalue()


def test_encode_is_bit_exact_and_keeps_format():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((4000, 2)) * 3000).astype(np.int16)
    data, info = wds.encode(_wav(x, 250_000, "PCM_16"))
    y, sr = sf.read(io.BytesIO(data), dtype="int16")
    assert sr == 250_000 and y.shape == (4000, 2) and np.array_equal(x, y)
    assert info["lossless"] and info["flac_subtype"] == "PCM_16" and info["channels"] == 2


def test_encode_cut_and_float_source():
    x = np.linspace(-0.5, 0.5, 1000)
    data, info = wds.encode(_wav(x, 1000, "FLOAT"), t0=0.1, t1=0.6)
    y, _ = sf.read(io.BytesIO(data))
    assert len(y) == 500 and not info["lossless"] and info["flac_subtype"] == "PCM_24"
    assert np.allclose(y, x[100:600], atol=1e-6)


def test_build_writes_shards_index_and_schema(tmp_path):
    x = np.zeros(800, dtype=np.int16)
    items = [dict(raw=_wav(x, 8000, "PCM_16"), meta=wds.sample_meta(
        f"k{i}", "toy", f"f{i}.wav", species="cat", behavior_label="brushing", behavior_label_kind="context"))
        for i in range(3)]
    info = wds.build("toy", iter(items), {"note": "x"}, workers=1, out_root=tmp_path)
    assert info["n_samples"] == 3 and info["behavior_labels"] == {"brushing": 3}
    with tarfile.open(tmp_path / "toy" / "toy-000000.tar") as t:
        names = t.getnames()
        meta = json.loads(t.extractfile("k0.json").read())
    assert names[:2] == ["k0.flac", "k0.json"]
    assert {"behavior_label", "behavior_label_kind", "audio", "events", "experiment_clips", "original"} <= set(meta)


def test_safe_key():
    assert wds.safe_key("Audio S001_bark.wav") == "Audio_S001_bark_wav"
