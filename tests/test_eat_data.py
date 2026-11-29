import io
import zipfile

import numpy as np
import soundfile as sf

from hackatum.finetune.eat_data import build, read_entry, rewrite_root, select_sources


def _fake_release(path, sources, prefix="REL/"):
    rng = np.random.default_rng(0)
    clips = {}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for s in sources:
            x = (rng.standard_normal(8000) * 3000).astype(np.int16)
            buf = io.BytesIO()
            sf.write(buf, x, 8000, format="WAV", subtype="PCM_16")
            z.writestr(f"{prefix}wav/08000Hz/{s}.wav", buf.getvalue())
            clips[s] = x.astype(np.float32) / 32768
    return clips


def test_select_sources_excludes_and_is_seeded():
    srcs = [f"s{i}" for i in range(20)]
    a = select_sources(srcs, {"s3", "s4"})
    assert set(a) == set(srcs) - {"s3", "s4"}
    assert a == select_sources(srcs, {"s3", "s4"})  # deterministic
    assert len(select_sources(srcs, set(), limit=5)) == 5


def test_build_shards_roundtrip(tmp_path):
    srcs = [f"clip{i:02d}" for i in range(10)]
    clips = _fake_release(tmp_path / "rel.zip", srcs)
    info = build(tmp_path / "rel.zip", tmp_path / "out", {"clip00", "clip01"}, srcs, shards=3, workers=1,
                 zip_prefix="REL/")
    assert info["n_clips"] == 8
    lines = (tmp_path / "out" / "train.tsv").read_text().splitlines()
    root = lines[0]
    assert len(lines) == 9
    for z in (tmp_path / "out" / "shards").glob("*.zip"):
        assert all(i.compress_type == zipfile.ZIP_STORED for i in zipfile.ZipFile(z).infolist())
    seen = set()
    for line in lines[1:]:
        rel, n = line.split("\t")
        x, sr = read_entry(root, rel)
        assert sr == 8000 and len(x) == int(n) == 8000
        src = next(s for s, y in clips.items() if len(y) == len(x) and np.array_equal(y, x))  # lossless
        seen.add(src)
    assert seen == set(srcs) - {"clip00", "clip01"}
    rewrite_root(tmp_path / "out" / "train.tsv", tmp_path / "moved.tsv", tmp_path / "elsewhere")
    moved = (tmp_path / "moved.tsv").read_text().splitlines()
    assert moved[0].endswith("elsewhere") and moved[1:] == lines[1:]
