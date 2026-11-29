"""Synthetic tests of cluster_qap, anchors and self-training (planted isometry + noise; CPU, tiny)."""

import json

import numpy as np
import pytest
from test_align import D_A, D_T, N_CLS, _acc, _script, fake_storage, synth  # noqa: F401

from hackatum.deprecated import align


def class_means(T, texts, classes):
    lab = texts["label"].to_numpy()
    return np.stack([align.l2(align.l2(T)[lab == c].mean(0)) for c in classes]).astype(np.float32)


def setup(noise=0.25, seed=0):
    X, T, texts, lab = synth(seed=seed, noise=noise)
    classes = sorted(set(lab))
    y = np.array([classes.index(c) for c in lab])
    return X, T, texts, lab, class_means(T, texts, classes), y


def pseudo_acc(mapper, y):
    pl = np.asarray(mapper.info["pseudo_labels"])
    return float((pl == y).mean())


@pytest.mark.parametrize("params,solver", [
    ({}, "exhaustive"),  # K = C = 8 <= 9
    ({"solver": "mpopt"}, "mpopt"),
    ({"m": 2}, "gw"),
    ({"m": 2, "solver": "mpopt"}, "mpopt"),
    ({"m": 2, "solver": "ls", "drop_frac": 0.25}, "ls"),
    ({"m": 3}, "gw"),
    ({"n_kmeans_init": 3}, "exhaustive"),
    ({"n_kmeans_init": 3, "consensus": "best"}, "exhaustive"),
])
def test_cluster_qap_recovers_planted_rotation(params, solver):
    X, T, texts, lab, B, y = setup()
    mapper = align.fit("cluster_qap", X, B, seed=0, gw_restarts=5, **params)
    assert mapper.info["solver"] == solver and mapper.info["num_clusters"] == params.get("m", 1) * N_CLS
    pl = np.asarray(mapper.info["pseudo_labels"])
    assert (pl[pl >= 0] == y[pl >= 0]).mean() > 0.9, mapper.info["matching"]
    assert abs((pl < 0).mean() - params.get("drop_frac", 0.0)) < 0.1
    m, _ = _acc(mapper, X, T, texts, lab, n_null=5)
    assert m["acc"] > 0.9
    if solver == "exhaustive":
        assert mapper.info["matching"][0]["qap_margin"] > 0
    if "n_kmeans_init" in params:
        assert mapper.info["n_kmeans_init"] == 3 and mapper.info["kmeans_agreement"] > 0.9


def test_exhaustive_qap_is_exact():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((6, 5))
    perm = rng.permutation(6)
    b = np.empty_like(a)
    b[perm] = a  # a[i] <-> b[perm[i]]
    ka, kb = align._centre_kernel(a)[0], align._centre_kernel(b)[0]
    found, obj, second = align._exhaustive_qap(ka, kb, None)
    assert found.tolist() == perm.tolist() and obj > second and np.isclose(obj, (ka * ka).sum())


def test_anchors_fix_an_ambiguous_matching():
    """Class centres on a regular simplex: every permutation fits equally well, so only anchors can identify it."""
    rng = np.random.default_rng(0)
    c, n_per = 6, 40
    centers = np.eye(c, D_A) * 3.0
    q, _ = np.linalg.qr(rng.standard_normal((D_T, D_A)))
    y = np.repeat(np.arange(c), n_per)
    X = (centers[y] + 0.2 * rng.standard_normal((len(y), D_A))).astype(np.float32)
    B = (centers @ q.T).astype(np.float32)
    anchors = (np.stack([align.l2(X)[y == k].mean(0) for k in range(c - 1)]), B[: c - 1])
    for solver, extra in (("exhaustive", {}), ("mpopt", {}), ("gw", {"m": 2, "gw_restarts": 5})):
        m = align.fit("cluster_qap", X, B, seed=0, solver=solver, anchors=anchors, **extra)
        assert pseudo_acc(m, y) > 0.95, solver
        assert m.info["n_anchors"] == c - 1
    with pytest.raises(ValueError):
        align.fit("random_rotation", X, B, 0, anchors=anchors)
    with pytest.raises(TypeError):
        align.fit("cluster_qap", X, B, 0, anchors=(np.array([["a"]]), B[:1]))


def test_geowarp_takes_anchors():
    X, T, texts, lab, B, y = setup()
    classes = sorted(set(lab))
    anchors = (np.stack([align.l2(X)[lab == c].mean(0) for c in classes[:3]]), B[:3])
    mapper = align.fit("geowarp", X, T, seed=0, anchors=anchors, num_clusters=N_CLS, num_restarts=2,
                       num_iterations=5)
    assert mapper.info["n_anchors"] == 3
    assert _acc(mapper, X, T, texts, lab, n_null=3)[0]["acc"] > 0.9


def test_self_train_improves_a_noisy_start():
    X, T, texts, lab, B, y = setup(noise=1.5)
    groups = np.repeat(np.arange(N_CLS), 12)
    # start: Procrustes on one clip per class (8 pairs in 24 dims: under-determined)
    idx = np.array([np.flatnonzero(y == c)[0] for c in range(N_CLS)])
    pairs = (X[idx], B)
    accs = {}
    for assign in ("nearest", "balanced"):
        mapper = align.fit("procrustes_fewpair", X, T, 0, pairs=pairs, text_groups=groups, self_train=4,
                           self_train_frac=0.5, self_train_assign=assign)
        assert len(mapper.rounds) == 5 and len(mapper.info["self_train_rounds"]) == 4
        assert np.allclose(mapper.rounds[-1], mapper.weight)
        from hackatum.deprecated import evaluate

        acc = evaluate.accuracy_per_weight(mapper, mapper.rounds, X, T, texts, {"species": lab})["species"]
        accs[assign] = acc
        assert acc[-1] > acc[0] + 0.05 and acc[-1] > 0.88, (assign, acc)
        w = mapper.weight
        assert np.allclose(w @ w.T, np.eye(w.shape[0]), atol=1e-4)
    # without groups every text is its own target; works after cluster_qap on class means too
    m = align.fit("cluster_qap", X, B, 0, self_train=2)
    assert len(m.rounds) == 3
    with pytest.raises(TypeError):
        align.fit("random_rotation", X, T, 0, text_groups=np.array(["a"] * len(T)), self_train=1)


def test_sinkhorn_assign_balances():
    rng = np.random.default_rng(0)
    s = rng.standard_normal((400, 5)) * 0.1
    s[:, 0] += 0.3  # a hub class that wins everything
    assert (s.argmax(1) == 0).mean() > 0.8
    counts = np.bincount(align.sinkhorn_assign(s).argmax(1), minlength=5)
    assert counts.min() > 50 and counts.max() < 110


def test_runner_cluster_qap_anchors_fewpair_selftrain(fake_storage):  # noqa: F811
    base = ["--dataset", "toy", "--audio-encoder", "enc", "--text-encoder", "tenc", "--text-set", "v1",
            "--n-null", "5", "--no-per-clip"]
    run = _script().main
    run(base + ["--method", "cluster_qap", "--tag", "cq", "--param", "self_train=2"])
    run(base + ["--method", "cluster_qap", "--tag", "cqa", "--anchor-classes", "2", "--param", "m=2",
                "--param", "gw_restarts=3"])
    run(base + ["--method", "geowarp", "--tag", "gwa", "--anchor-classes", "3", "--param", "num_clusters=8",
                "--param", "num_restarts=2", "--param", "num_iterations=5", "--param", "self_train=1"])
    run(base + ["--method", "procrustes_fewpair", "--tag", "fp", "--anchors-per-class", "1", "3", "5"])
    run(base + ["--method", "procrustes_fewpair", "--tag", "fpa", "--anchor-classes", "4"])
    res = {}
    for f in (fake_storage / "results").glob("*.json"):
        r = json.loads(f.read_text())
        res.setdefault(r["tag"], []).append(r)
    cq = res["cq"][0]
    assert not cq["oracle"] and cq["text_reduce"] == "class_mean" and cq["n_anchor_classes"] == 0
    assert cq["fit_info"]["pseudo_label_acc"] > 0.9 and cq["metrics"]["species"]["acc"] > 0.9
    assert len(cq["fit_info"]["self_train_acc"]["species"]) == 3 and "pseudo_labels" not in cq["fit_info"]
    cqa = res["cqa"][0]
    assert cqa["oracle"] and cqa["n_anchor_classes"] == 2 and len(cqa["anchor_classes"]) == 2
    assert cqa["fit_info"]["n_anchors"] == 2 and cqa["metrics"]["species"]["acc_non_anchor"] > 0.9
    assert cqa["n_eval_clips"] == cq["n_eval_clips"]  # nothing excluded
    gwa = res["gwa"][0]
    assert gwa["oracle"] and gwa["fit_info"]["n_anchors"] == 3 and gwa["metrics"]["species"]["acc"] > 0.9
    fp = sorted(res["fp"], key=lambda r: r["anchors_per_class"])
    assert [r["anchors_per_class"] for r in fp] == [1, 3, 5]
    assert [r["fit_info"]["n_pairs"] for r in fp] == [N_CLS, 3 * N_CLS, 5 * N_CLS]
    assert len({r["run_id"] for r in fp}) == 3 and fp[0]["n_eval_clips"] - fp[2]["n_eval_clips"] == 4 * N_CLS
    fpa = res["fpa"][0]
    assert fpa["oracle"] and fpa["fit_info"]["n_pairs"] == 4 and fpa["anchors_per_class"] is None
    assert fpa["n_eval_clips"] == cq["n_eval_clips"] and "anchors_per_class" not in fpa["params"]


def test_csls_and_balanced_assignment_undo_a_hub():
    """One text direction is close to every clip (a hub): plain nearest-text collapses, the corrections do not."""
    from hackatum.deprecated import evaluate

    rng = np.random.default_rng(0)
    c, d = 6, 16
    y = np.repeat(np.arange(c), 50)
    centers = align.l2(rng.standard_normal((c, d)))
    common = align.l2(rng.standard_normal(d))
    z = align.l2(centers[y] + 0.15 * rng.standard_normal((len(y), d)) + 1.0 * common)
    text_cls = np.repeat(np.arange(c), 4)
    t = centers[text_cls] + 0.05 * rng.standard_normal((len(text_cls), d))
    t[text_cls == 0] += 3.0 * common  # class 0's texts point along the direction all clips share
    t = align.l2(t)
    m = evaluate.score_level(z, t, text_cls, y, c)
    assert m["acc"] < 0.6 and m["acc_csls"] > 0.9 and m["acc_balanced"] > 0.9, m
    s = rng.standard_normal((30, 7))
    r = evaluate.csls(s, k=3, k_clips=3)
    assert r.shape == s.shape and np.isclose(r[0, 0], 2 * s[0, 0] - np.sort(s[0])[-3:].mean() - np.sort(s[:, 0])[-3:].mean())
    # existing metrics are untouched and the new ones get nulls and p-values like the others
    X, T, texts, lab = synth()
    mapper = align.fit("procrustes_full", X, T, 0, pairs=(X, np.stack([T[texts["label"].to_numpy() == c].mean(0)
                                                                       for c in lab])))
    met, base = evaluate.evaluate(mapper, X, T, texts, {"species": lab}, n_null=5, seed=0)
    sp = met["species"]
    assert sp["acc_csls"] > 0.9 and sp["acc_balanced"] > 0.9 and "p_acc_csls" in sp and "p_shuffled_acc_balanced" in sp
    assert "acc_csls" in base["random_rotation"]["species"] and sp["gate"] == (
        sp["acc"] > sp["chance"] and sp["p_value"] < 0.05 and sp["p_shuffled_acc"] < 0.05)
