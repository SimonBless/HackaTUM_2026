"""Dataset builders on tiny fake inputs (no shared storage)."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

sf = pytest.importorskip("soundfile")

from hackatum import manifest  # noqa: E402
from hackatum.datasets.common import grouped_stratified_split  # noqa: E402


def _wav_bytes(n, sr, ch=1, seed=0, subtype="PCM_16"):
    x = np.random.default_rng(seed).uniform(-0.5, 0.5, (n, ch) if ch > 1 else n).astype("float32")
    b = io.BytesIO()
    sf.write(b, x, sr, format="WAV", subtype=subtype)
    return b.getvalue()


def test_grouped_split_keeps_groups_together():
    labels = pd.Series(["a"] * 50 + ["b"] * 50)
    groups = pd.Series([f"g{i // 2}" for i in range(100)])
    s = grouped_stratified_split(labels, groups)
    assert set(s) == {"fit", "heldout"}
    assert (pd.DataFrame(dict(g=groups, s=s)).groupby("g").s.nunique() == 1).all()
    for cls in "ab":
        assert 6 <= (s[labels == cls] == "heldout").sum() <= 14


def test_zebra_finch(tmp_path, monkeypatch):
    from hackatum.datasets import zebra_finch

    monkeypatch.setattr(manifest, "MANIFESTS", tmp_path / "manifests")
    src = tmp_path / "raw"
    src.mkdir()
    names = [f"BirdAA{i:04d}_110302-DC-0{i}.wav" for i in range(5)] + [
        "HPiHPi4748_110706-NestC-01.wav", "GreRas2400_110615_TetC-01.wav", "Unknown_110302-AggC-01.wav",
        "WeirdName.wav", "BirdBB0001_110302-WC-01.wav",
    ]
    with zipfile.ZipFile(src / "AdultVocalizations.zip", "w") as z:
        for i, n in enumerate(names):
            z.writestr(n, _wav_bytes(441, 44100, ch=2, seed=i))
        z.writestr("Unknown000_110302-AggC-01.wav", _wav_bytes(441, 44100, ch=2, seed=7))  # duplicate audio
    with zipfile.ZipFile(src / "ChickVocalizations.zip", "w") as z:
        z.writestr("LblBlu1630_110225-Beggseq-01.wav", _wav_bytes(882, 44100, seed=99))
    df, rep = zebra_finch.build(src, tmp_path / "audio")
    manifest.save(df, "zebra_finch")
    m = manifest.load("zebra_finch")
    assert len(m) == 10  # 11 files - 1 unparsed - 1 duplicate
    assert rep["unparsed"] == ["AdultVocalizations.zip:WeirdName.wav"]
    assert len(rep["dropped_duplicates"]) == 1
    by = m.set_index("vt_raw")
    assert by.loc["NestC", "caller_id"] == "HpiHpi4748" and by.loc["NestC", "call_type"] == "Ne"
    assert by.loc["TetC", "call_type"] == "Te"
    assert by.loc["WC", "call_type"] == "Wh"
    assert by.loc["AggC", "caller_id"] == ""
    assert by.loc["Beggseq", "age"] == "chick"
    x, sr = sf.read(by.loc["Beggseq", "audio_path"])
    assert sr == 44100 and x.ndim == 1 and len(x) == 882


def test_esc50(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from hackatum.datasets import esc50

    rows = []
    for i in range(20):
        cat = ["dog", "chainsaw"][i % 2]
        rows.append(dict(filename=f"1-{i}-A-0.wav", fold=1 + i % 5, target=0, category=cat, esc10=True,
                         src_file=i, take="A", audio=dict(bytes=_wav_bytes(4410, 44100, seed=i), path=None)))
    (tmp_path / "data").mkdir()
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data" / "train-0.parquet")
    df = manifest.validate(esc50.build(tmp_path / "data", tmp_path / "audio"))
    assert len(df) == 20 and df.is_animal.sum() == 10
    assert (df[df.split == "heldout"].groupby("species").size() == 2).all()
    assert df.sample_rate.eq(44100).all() and np.allclose(df.duration_s, 0.1)


def test_watkins(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from hackatum.datasets import watkins

    def row(i, name, label, n=800, sr=8000, subtype="PCM_16"):
        return {"Unnamed: 0": i, "path": dict(bytes=_wav_bytes(n, sr, seed=i, subtype=subtype), path=name), "label": label}

    train = [row(i, f"6100{i % 2}{i:03d}.wav", ["Walrus", "Narwhal"][i % 2]) for i in range(20)]
    train.append(row(100, "99001001.wav", "Walrus", n=600 * 25, sr=600))  # 25 s at 600 Hz -> cut to 10 s
    train.append(row(101, "99001002.wav", "Walrus", subtype="PCM_U8"))
    train.append(row(102, "99001003.wav", "Walrus"))  # conflicting label, see test shard
    (tmp_path / "data").mkdir()
    pq.write_table(pa.Table.from_pylist(train), tmp_path / "data" / "train-00000-of-00001.parquet")
    pq.write_table(pa.Table.from_pylist(train[:3]), tmp_path / "data" / "train_low-00000-of-00001.parquet")
    pq.write_table(pa.Table.from_pylist([row(102, "99001003.wav", "Narwhal")]),
                   tmp_path / "data" / "test-00000-of-00001.parquet")
    df, rep = watkins.build(tmp_path / "data", tmp_path / "audio")
    df = manifest.validate(df)
    assert rep["conflicting_labels"] == ["99001003.wav"]
    assert len(df) == 22 and df.clip_id.is_unique  # 23 distinct files - 1 conflict; train_low duplicates merged
    by = df.set_index("clip_id")
    assert by.loc["61000000", "beans_split"] == "train+train_low" and by.loc["61000000", "recording"] == "61000"
    assert by.loc["99001001", "sample_rate"] == 600 and np.isclose(by.loc["99001001", "duration_s"], watkins.MAX_S)
    assert np.isclose(by.loc["99001001", "source_duration_s"], 25.0)
    x, sr = sf.read(by.loc["99001001", "audio_path"])
    assert sr == 600 and len(x) == 6000
    assert (df[df.split == "heldout"].groupby("species").size() >= 2).all()
    assert set(df.species) == {"Walrus", "Narwhal"} and (df.call_type == "").all()
    df2, _ = watkins.build(tmp_path / "data", tmp_path / "audio")  # second run re-uses the WAVs, same manifest
    pd.testing.assert_frame_equal(df2, df.astype(df2.dtypes.to_dict()))


def test_watkins_loudest_window():
    from hackatum.datasets.watkins import loudest_window

    x = np.zeros(1000, np.float32)
    x[600:700] = 1.0
    a, b = loudest_window(x, 100, 2.0)
    assert b - a == 200 and a <= 600 and b >= 700
    assert loudest_window(x[:150], 100, 2.0) == (0, 150)


def test_animal_sounds(tmp_path):
    from hackatum.datasets import animal_sounds

    src = tmp_path / "animal-sounds"
    for part in animal_sounds.PARTS:
        (src / part).mkdir(parents=True)
    k = 0
    dogs = []
    for d in range(10):
        for j, ctx in enumerate(["aggression", "contact", "play"] * 2):
            name = f"Dog{d}-{j}-{ctx[0].upper()}.aif"
            n = 44100 * 12 if (d, j) == (0, 0) else 4410  # one 12 s bout -> cut to 10 s
            x = np.random.default_rng(k).uniform(-0.5, 0.5, (n, 2)).astype("float32")
            sf.write(src / "dogs" / name, x, 44100, format="AIFF", subtype="PCM_16")
            dogs.append((name, f"Dog{d}", ctx))
            k += 1
    (src / "dogs" / "Dog0-0-A.wav").write_bytes(_wav_bytes(4410, 44100, ch=2, seed=999))  # same stem as an .aif
    dogs.append(("Dog0-0-A.wav", "Dog0", "aggression"))
    pd.DataFrame(dogs, columns=["file_name", "name", "context"]).to_csv(src / "dogs" / "metadata.csv", index=False)
    otter = []
    for i in range(10):
        name = f"Audio_S{i:03d}_{['bark', 'hum'][i % 2]}.wav"
        (src / "giant_otter" / name).write_bytes(_wav_bytes(960, 96000, seed=k + i, subtype="PCM_24"))
        (src / "giant_otter" / name.replace("Audio_", "Audio ")).write_bytes(b"copy without metadata")
        otter.append((name, ["bark", "Hum"][i % 2]))
    pd.DataFrame(otter, columns=["file_name", "label"]).to_csv(src / "giant_otter" / "metadata.csv", index=False)
    mac = []
    for i in range(40):
        name = f"{['AL', 'BE'][i % 2]}{i}.wav"
        (src / "macaque" / name).write_bytes(_wav_bytes(2441, 24414, seed=100 + i))
        mac.append((["AL", "BE"][i % 2], "train", name))
    pd.DataFrame(mac, columns=["label", "split", "file_name"]).to_csv(src / "macaque" / "metadata.csv", index=False)
    orca = []
    for i in range(10):
        (src / "orca" / f"{i}.wav").write_bytes(_wav_bytes(4410, 44100, seed=200 + i))
        orca.append((f"{i}.wav", ["call", "no_call"][i % 2]))
    pd.DataFrame(orca, columns=["file_name", "label"]).to_csv(src / "orca" / "metadata.csv", index=False)

    df = manifest.validate(animal_sounds.build(src, tmp_path / "audio"))
    assert df.groupby("part").size().to_dict() == {"dogs": 60, "giant_otter": 10, "macaque": 40, "orca": 10}
    assert not df.clip_id.str.contains(r"\s").any()
    dogs_df = df[df.part == "dogs"]
    assert (dogs_df.groupby("caller_id").split.nunique() == 1).all() and set(dogs_df.split) == {"fit", "heldout"}
    long = df.set_index("clip_id").loc["dogs_Dog0-0-A"]
    assert np.isclose(long.duration_s, 10.0) and np.isclose(long.source_duration_s, 12.0) and long.n_channels_source == 2
    assert sf.read(long.audio_path)[0].ndim == 1
    assert set(df[df.part == "giant_otter"].call_type) == {"bark", "hum"}
    assert set(df[df.part == "macaque"].call_type) == {"coo"} and set(df[df.part == "macaque"].caller_id) == {"AL", "BE"}
    assert set(df.label) >= {"dog | play", "giant otter | hum", "macaque | coo", "killer whale | no_call"}


def _toy_manifest(dataset, level, counts, n_unlabelled=0):
    rows = []
    for code, n in counts.items():
        for i in range(n):
            rows.append(dict(clip_id=f"{code.replace(' ', '_')}_{i}", dataset=dataset, audio_path=f"/x/{dataset}/{code}_{i}.wav",
                             sample_rate=8000, duration_s=1.0, source="s", species="", call_type="", caller_id="",
                             split="heldout" if i % 5 == 0 else "fit"))
            rows[-1][level] = code
    for i in range(n_unlabelled):
        rows.append(dict(clip_id=f"u_{i}", dataset=dataset, audio_path="/x/u.wav", sample_rate=8000, duration_s=1.0,
                         source="s", species="", call_type="", caller_id="", split="unlabelled"))
    return manifest.validate(pd.DataFrame(rows))


def test_animal_mix_select_and_pool(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    from hackatum import cache, pool
    from hackatum.datasets import animal_mix

    ms = {
        "esc50": _toy_manifest("esc50", "species", {"dog": 40, "chainsaw": 40, "frog": 40}),
        "meerkat": _toy_manifest("meerkat", "call_type", {"cc": 300, "al": 12}, n_unlabelled=20),
        "animal_sounds": _toy_manifest("animal_sounds", "call_type", {"coo": 150, "call": 30, "growl": 9, "whine": 20}),
    }
    df = manifest.validate(animal_mix.select(ms))
    counts = df.groupby("species").size().to_dict()
    assert counts == {"dog barking": 40, "frog croaking": 40, "meerkat close call": 100, "meerkat alarm call": 12,
                      "macaque coo call": 100, "giant otter whine": 20}  # chainsaw, orca, unlabelled, <10 dropped
    cc = df[df.species == "meerkat close call"]
    assert (cc.split == "heldout").sum() == 20 and (cc.split == "fit").sum() == 80
    assert (df.clip_id == df.origin_dataset + "__" + df.origin_clip_id).all() and (df.call_type == "").all()
    src = ms["meerkat"].set_index("clip_id")
    assert (src.loc[cc.origin_clip_id, "split"].to_numpy() == cc.split.to_numpy()).all()  # split inherited
    pd.testing.assert_frame_equal(df, manifest.validate(animal_mix.select(ms)))  # deterministic

    monkeypatch.setattr(cache, "EMBEDDINGS", tmp_path)
    for k, (origin, m) in enumerate(ms.items()):
        x = np.full((len(m), 4), k, np.float32) + np.arange(len(m))[:, None] / 1000
        cache.save_audio(origin, "fake", "resample", {1: x, 2: -x}, m.clip_id.tolist(),
                         {"checkpoint": "c", "sample_rate": 8000, "num_layers": 2})
    out = pool.pool_audio(df, "animal_mix", "fake")
    assert out["n_clips"] == len(df) and out["layers"] == [1, 2]
    x, ids, info = cache.load_audio("animal_mix", "fake", layer=1)
    assert ids == df.clip_id.tolist() and info["pooled"] and set(info["pooled_from"]) == set(ms)
    row = df.index[df.clip_id == "meerkat__al_3"][0]
    want = 1 + ms["meerkat"].clip_id.tolist().index("al_3") / 1000
    assert np.allclose(x[row], want, atol=1e-3)
    assert pool.missing_origins(df, "other") == sorted(ms)
    with pytest.raises(FileNotFoundError):
        pool.pool_audio(df, "animal_mix", "other")


def test_animal_mix_configs_in_sync():
    """The committed animal_mix configs equal what scripts/make_animal_mix_configs.py would write."""
    import importlib.util

    pytest.importorskip("yaml")
    from hackatum import text_sets
    from hackatum.datasets import animal_mix
    from hackatum.paths import REPO_ROOT

    spec = importlib.util.spec_from_file_location("mk", REPO_ROOT / "scripts" / "make_animal_mix_configs.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    classes, descs = animal_mix.text_config()
    assert 60 <= len(classes) <= 120
    assert text_sets.class_names("animal_mix") == ("species", classes)
    assert (text_sets.CONFIGS / "descriptions" / "animal_mix.yaml").read_text() == mk.descriptions_text(descs)
    text = (text_sets.CONFIGS / "class_names.yaml").read_text()
    assert mk.replace_block(text, mk.class_block(classes)) == text


def test_inat_mini(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from hackatum.datasets import inat_mini

    sr = 22050
    spec = {"Aa aa": [12, 12, 3, 40], "Bb bb": [7, 7, 7], "Cc cc": [6, 6, 6], "Dd dd": [5, 5], "Ee ee": [30]}
    rows, k = [], 0
    for label, durs in spec.items():
        for d in durs:
            rows.append(dict(audio=dict(bytes=_wav_bytes(int(d * sr), sr, seed=k), path=f"rec{k:02d}.wav"), label=label))
            k += 1
    (tmp_path / "data").mkdir()
    pq.write_table(pa.Table.from_pylist(rows[:6]), tmp_path / "data" / "train-00000-of-00002.parquet")
    pq.write_table(pa.Table.from_pylist(rows[6:]), tmp_path / "data" / "train-00001-of-00002.parquet")
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data" / "test-00000-of-00001.parquet")  # ignored copy
    assert inat_mini.select_species(pd.Series([r["label"] for r in rows]), n_species=2) == ["Aa aa", "Bb bb"]
    df = manifest.validate(inat_mini.build(tmp_path / "data", tmp_path / "audio", n_species=2))
    assert set(df.species) == {"Aa aa", "Bb bb"} and df.clip_id.is_unique
    # Aa: 2 + 2 + 1 (3 s recording kept whole) + 5 (loudest of 8 chunks); Bb: 1 chunk per 7 s recording
    assert df.groupby("species").size().to_dict() == {"Aa aa": 10, "Bb bb": 3}
    assert np.isclose(df.duration_s, 5.0).sum() == 12 and np.isclose(df.duration_s.min(), 3.0)
    assert (df.groupby("recording").split.nunique() == 1).all()  # recording-disjoint
    assert (df[df.split == "heldout"].groupby("species").size() >= 1).all()
    assert df.sample_rate.eq(sr).all()


def test_inat_mini_chunks():
    from hackatum.datasets.inat_mini import chunks

    x = np.zeros(1000, np.float32)
    x[400:500] = 1.0
    x[800:900] = 0.5
    got = chunks(x, 100, clip_s=1.0, per_recording=2)
    assert got == [(0, 400, 500), (1, 800, 900)]
    assert chunks(x[:50], 100, clip_s=1.0) == [(0, 0, 50)]


def test_meerkat(tmp_path):
    h5py = pytest.importorskip("h5py")
    from hackatum.datasets import meerkat

    sr = 8000
    zpath = tmp_path / "mk.zip"
    events = {  # src -> [(lbl, foc, t0, t1)]
        "a" * 32: [("cc", 1, 1.0, 1.1), ("cc", 1, 3.0, 3.1), ("cc", 1, 5.0, 5.1), ("sn", 0, 7.0, 7.03)],
        "b" * 32: [("cc", 0, 2.0, 2.1), ("synch", 1, 2.05, 3.3), ("al", 1, 9.95, 10.0)],
        "c" * 32: [("soc", 1, 0.1, 0.3)],
    }
    with zipfile.ZipFile(zpath, "w") as z:
        for k, src in enumerate(list(events) + ["d" * 32, "e" * 32]):
            z.writestr(f"MK/wav/08000Hz/{src}.wav", _wav_bytes(10 * sr, sr, seed=k))
            b = io.BytesIO()
            with h5py.File(b, "w") as f:
                ev = events.get(src, [])
                if ev:
                    f["lbl"] = np.array([e[0].encode() for e in ev], dtype=object)
                    f["lbl_cat"] = np.zeros(len(ev), dtype=np.int64)
                    f["foc"] = np.array([e[1] for e in ev])
                    f["start_time_lbl"] = np.array([e[2] for e in ev])
                    f["end_time_lbl"] = np.array([e[3] for e in ev])
                else:
                    f["lbl"] = np.array([], dtype=np.float64)
            z.writestr(f"MK/lbl/08000Hz/{src}.h5", b.getvalue())
    df = manifest.validate(meerkat.build(zpath, tmp_path / "audio", tmp_path / "index", workers=2))
    lab = df[df.split != "unlabelled"]
    # cc of "a" capped at 2 per source clip; cc of "b" overlaps synch -> dropped; al truncated -> dropped
    assert sorted(lab.call_type) == ["cc", "cc", "sn", "soc"]
    assert (lab.duration_s >= meerkat.MIN_S - 1e-9).all() and (lab.duration_s <= meerkat.MAX_S + 1e-9).all()
    unl = df[df.split == "unlabelled"]
    assert len(unl) == 2 and (unl.call_type == "").all() and np.allclose(unl.duration_s, 2.0)
    assert df.sample_rate.eq(sr).all()


def test_group_disjoint_split():
    from hackatum.datasets.common import group_disjoint_split

    rng = np.random.default_rng(1)
    groups = pd.Series([f"bird{i % 12}" for i in range(600)])
    labels = pd.Series(rng.choice(list("abcd"), 600))
    s = group_disjoint_split(labels, groups)
    assert (pd.DataFrame(dict(g=groups, s=s)).groupby("g").s.nunique() == 1).all()
    share = (s == "heldout").groupby(labels).mean()
    assert ((share > 0.1) & (share < 0.3)).all()
