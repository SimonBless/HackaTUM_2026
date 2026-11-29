"""Synthetic tests of the bridge methods (identity / pivot / pseudo_procrustes) and the label-free objectives.

Toy world: class centres in a latent space; the "animal encoder" A, the bridge model's audio tower P and its text
tower Pt all see the latent through different linear maps + noise; Pt is close to P (a shared audio-text space).
"""

import json

import numpy as np
import pandas as pd
import pytest
from test_align import _acc, _script  # noqa: F401

from hackatum.deprecated import align

C, D_LAT, D_A, D_P, D_Q = 6, 12, 20, 16, 30


def world(seed=0, n_per=50, t_per=8, p_noise=0.3):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((C, D_LAT)) * 2.0
    y = np.repeat(np.arange(C), n_per)
    lat = centres[y] + 0.3 * rng.standard_normal((len(y), D_LAT))
    ma = rng.standard_normal((D_LAT, D_A))
    mp, _ = np.linalg.qr(rng.standard_normal((D_P, D_LAT)))
    mp = mp.T  # [D_LAT, D_P] isometry: P audio and P text share coordinates
    mq = rng.standard_normal((D_LAT, D_Q))
    XA = lat @ ma + 0.1 * rng.standard_normal((len(y), D_A))
    XP = lat @ mp + p_noise * rng.standard_normal((len(y), D_P))  # weak bridge: noisy P audio
    yt = np.repeat(np.arange(C), t_per)
    tlat = centres[yt] + 0.3 * rng.standard_normal((len(yt), D_LAT))
    TP = tlat @ mp
    TQ = tlat @ mq
    names = np.array([f"class{c}" for c in range(C)])
    texts = pd.DataFrame({"text_id": [f"t{i}" for i in range(len(yt))], "text": [f"text {i}" for i in range(len(yt))],
                          "label_level": "species", "label": names[yt], "template": ""})
    f = np.float32
    return XA.astype(f), XP.astype(f), TP.astype(f), TQ.astype(f), texts, names[y]


def test_identity_zero_shot_and_null():
    XA, XP, TP, TQ, texts, lab = world()
    for center in (False, True):
        m = align.fit("identity", XP, TP, 0, center=center)
        assert isinstance(m, align.PivotMapper)
        r, b = _acc(m, XP, TP, texts, lab, n_null=10)
        assert r["acc"] > 0.8 and r["p_value"] < 0.2
        assert b["random_rotation"]["species"]["acc"]["mean"] < 0.5
    with pytest.raises(ValueError):
        align.fit("identity", XA, TP, 0)  # different spaces


@pytest.mark.parametrize("pivot_map", ["ridge", "procrustes", "cca"])
def test_pivot_maps_animal_audio_into_bridge_space(pivot_map):
    XA, XP, TP, TQ, texts, lab = world()
    m = align.fit("pivot", XA, TP, 0, bridge=(XA, XP), pivot_map=pivot_map, cca_dim=D_LAT)
    assert m.info["pivot_map"] == pivot_map and m.info["n_bridge"] == len(XA) and m.info["bridge_cos"] > 0.5
    r, b = _acc(m, XA, TP, texts, lab, n_null=10)
    assert r["acc"] > 0.8, r["acc"]
    assert b["random_rotation"]["species"]["acc"]["mean"] < 0.5
    assert m.transform(XA).shape == (len(XA), D_P)


def test_pivot_guards():
    XA, XP, TP, TQ, texts, lab = world()
    assert align.fit("identity", XP, TP, 0).center_out  # centring is the default
    assert align.fit("pivot", XA, TP, 0, bridge=(XA, XP)).info["center"] is True
    assert not align.fit("identity", XP, TP, 0, center=False).center_out
    with pytest.raises(ValueError):
        align.fit("pivot", XA, TP, 0)  # no bridge
    with pytest.raises(ValueError):
        align.fit("geowarp", XA, TP, 0, bridge=(XA, XP))
    with pytest.raises(TypeError):
        align.fit("pivot", XA, TP, 0, bridge=(XA, lab))  # labels never enter


def test_pivot_with_text_pivot_ensemble():
    XA, XP, TP, TQ, texts, lab = world()
    Y = np.hstack([TP, TQ])
    for mode in ("p", "mapped", "ensemble"):
        m = align.fit("pivot", XA, Y, 0, bridge=(XA, XP), text_bridge=(TQ, TP), text_mode=mode, center=True)
        assert m.info["text_pivot"] and m.info["text_bridge_cos"] > 0.8
        assert m.transform_text(Y).shape == (len(Y), D_P)
        r, _ = _acc(m, XA, Y, texts, lab, n_null=5)
        assert r["acc"] > 0.8, (mode, r["acc"])


def test_pseudo_procrustes_beats_weak_bridge():
    """Very noisy P audio (weak zero-shot) + clean A: confident pseudo-labels fit a better map than P alone."""
    XA, XP, TP, TQ, texts, lab = world(p_noise=4.0)
    groups, uniq = pd.factorize(texts["label"])
    zs = np.stack([align.l2(XP) @ align.l2(align.l2(TP)[groups == g].mean(0)) for g in range(len(uniq))], 1)
    zs_acc = float((np.array(uniq)[zs.argmax(1)] == lab).mean())
    m = align.fit("pseudo_procrustes", XA, TQ, 0, zs_scores=zs.astype(np.float32), zs_groups=np.arange(len(uniq)),
                  text_groups=groups.astype(np.int64), pseudo_frac=0.3)
    keep = np.array(m.info["pseudo_keep"])
    assert abs(keep.mean() - 0.3) < 0.1 and m.info["pseudo_classes_used"] == C
    r, _ = _acc(m, XA, TQ, texts, lab, n_null=5)
    assert r["acc"] > zs_acc + 0.1 and r["acc"] > 0.8, (r["acc"], zs_acc)
    st = align.fit("pseudo_procrustes", XA, TQ, 0, zs_scores=zs.astype(np.float32), zs_groups=np.arange(len(uniq)),
                   text_groups=groups.astype(np.int64), self_train=2, pseudo_assign="balanced",
                   pseudo_per_class=False)
    assert len(st.rounds) == 3
    with pytest.raises(ValueError):
        align.fit("pseudo_procrustes", XA, TQ, 0)


def test_unsupervised_objectives_prefer_the_true_map():
    XA, XP, TP, TQ, texts, lab = world()
    groups = pd.factorize(texts["label"])[0]
    good = align.fit("identity", XP, TP, 0)
    bad = good.with_random_weight(3)
    og = align.unsupervised_objectives(good.transform(XP), good.transform_text(TP), groups)
    ob = align.unsupervised_objectives(bad.transform(XP), bad.transform_text(TP), groups)
    assert set(og) == {"mean_nn", "mutual_knn", "ot_cost", "gw_cost", "group_entropy"}
    assert og["ot_cost"] < ob["ot_cost"] and og["mean_nn"] > ob["mean_nn"]


@pytest.fixture
def bridge_storage(tmp_path, monkeypatch):
    import hackatum.cache as cache
    import hackatum.manifest as manifest
    import hackatum.results as results

    monkeypatch.setattr(manifest, "MANIFESTS", tmp_path / "manifests")
    monkeypatch.setattr(cache, "EMBEDDINGS", tmp_path / "emb")
    monkeypatch.setattr(results, "RESULTS", tmp_path / "results")
    XA, XP, TP, TQ, texts, lab = world()
    ids = [f"c{i}" for i in range(len(XA))]
    split = np.where(np.random.default_rng(0).random(len(XA)) < 0.75, "fit", "heldout")
    man = pd.DataFrame({"clip_id": ids, "dataset": "toy", "audio_path": [f"/x/{i}.wav" for i in ids],
                        "sample_rate": 16000, "duration_s": 1.0, "source": "toy", "species": lab,
                        "call_type": "", "caller_id": "", "split": split})
    manifest.save(man, "toy")
    order = np.random.default_rng(1).permutation(len(XA))
    cache.save_audio("toy", "animal", "resample", {3: XA}, ids, {})
    cache.save_audio("toy", "clap", "resample", {5: XP[order]}, [ids[i] for i in order], {})  # other row order
    cache.save_text("toy", "clap", "v1", TP, texts, {})
    cache.save_text("toy", "qwen", "v1", TQ, texts, {})
    return tmp_path


def test_runner_bridge_methods(bridge_storage):
    run = _script().main
    base = ["--dataset", "toy", "--text-set", "v1", "--n-null", "5", "--no-per-clip",
            "--pivot-audio-encoder", "clap"]
    run(base + ["--audio-encoder", "clap", "--text-encoder", "clap", "--method", "identity", "--tag", "zs"])
    run(base + ["--audio-encoder", "animal", "--text-encoder", "clap", "--method", "pivot", "--tag", "pivot"])
    run(base + ["--audio-encoder", "animal", "--text-encoder", "clap", "--method", "pivot", "--text-pivot", "qwen",
                "--param", "pivot_map=procrustes", "--tag", "pivot"])
    run(base + ["--audio-encoder", "animal", "--text-encoder", "qwen", "--method", "pseudo_procrustes",
                "--param", "pseudo_frac=0.3", "--param", "self_train=1", "--param", "pseudo_center=true",
                "--param", "whiten=x", "--param", "pca_dim_x=8", "--tag", "pseudo"])
    with pytest.raises(ValueError):  # pivot must score in P's text space
        run(base + ["--audio-encoder", "animal", "--text-encoder", "qwen", "--method", "pivot"])
    res = [json.loads(f.read_text()) for f in (bridge_storage / "results").glob("*.json")]
    assert len(res) == 4
    for r in res:
        assert r["oracle"] is False and r["metrics"]["species"]["acc"] > 0.7, (r["method"], r["metrics"])
        assert "mutual_knn" in r["fit_info"]["unsup"]
    pseudo = next(r for r in res if r["method"] == "pseudo_procrustes")
    assert pseudo["fit_info"]["pseudo_label_acc"] > 0.7 and "zs_assign" not in pseudo["fit_info"]
    assert next(r for r in res if r.get("text_pivot") == "qwen")["fit_info"]["text_corpus"] == "dataset"
