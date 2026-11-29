import itertools

import numpy as np
import pandas as pd
import pytest

from hackatum.deprecated import screen
from hackatum.deprecated.align import l2


def _sym(rng, n):
    m = rng.standard_normal((n, n))
    m = m + m.T
    np.fill_diagonal(m, 0)
    return m


def _objective(a, b, p):
    return float((a * b[p][:, p]).sum())


def test_two_opt_delta_and_local_optimum():
    rng = np.random.default_rng(0)
    n = 7
    a, b = _sym(rng, n), _sym(rng, n)
    starts = np.argsort(rng.random((20, n)), axis=1)
    out = screen.two_opt(a, b, starts)
    assert sorted(out[0]) == list(range(n))
    brute = max(_objective(a, b, np.array(p)) for p in itertools.permutations(range(n)))
    for s, o in zip(starts, out):
        obj = _objective(a, b, o)
        assert obj >= _objective(a, b, s) - 1e-9
        for i, j in itertools.combinations(range(n), 2):  # no improving swap left
            q = o.copy()
            q[i], q[j] = q[j], q[i]
            assert _objective(a, b, q) <= obj + 1e-8
    assert max(_objective(a, b, o) for o in out) == pytest.approx(brute)


def test_perm_scores_is_pearson():
    rng = np.random.default_rng(1)
    n = 6
    ka, kb = _sym(rng, n), _sym(rng, n)
    p = rng.permutation(n)
    got = screen.perm_scores(screen._standardise_offdiag(ka), screen._standardise_offdiag(kb), p[None])[0]
    iu = np.triu_indices(n, 1)
    assert got == pytest.approx(np.corrcoef(ka[iu], kb[p][:, p][iu])[0, 1])


def _two_views(rng, n_cls, d_a=24, d_t=40, n_per=30, noise=0.3, n_text=4):
    """Class structure shared up to a random rotation: audio clips and texts around rotated class prototypes."""
    proto = rng.standard_normal((n_cls, 12))
    ra, rt = rng.standard_normal((12, d_a)), np.linalg.qr(rng.standard_normal((d_t, 12)))[0].T
    ra = np.linalg.qr(ra.T)[0].T
    y = np.repeat(np.arange(n_cls), n_per)
    x = proto[y] @ ra + noise * rng.standard_normal((len(y), d_a))
    ty = np.repeat(np.arange(n_cls), n_text)
    t = proto[ty] @ rt + 0.05 * rng.standard_normal((len(ty), d_t))
    return x.astype(np.float32), y, t.astype(np.float32), ty


@pytest.mark.parametrize("n_cls", [6, 12])  # exhaustive and sampled / 2-opt branch
def test_matching_stats_recovers_shared_geometry(n_cls):
    rng = np.random.default_rng(2)
    x, y, t, ty = _two_views(rng, n_cls)
    ka = screen.centred_kernel(screen.class_centroids(l2(x), y, n_cls))
    kb = screen.centred_kernel(screen.class_centroids(l2(t), ty, n_cls))
    s = screen.matching_stats(ka, kb, n_perm=500, n_restarts=16)
    assert s["exhaustive"] == (n_cls <= 8)
    assert s["pearson"] > 0.8 and s["z"] > 3 and s["p"] < 0.01
    assert s["true_rank"] == 1 and s["true_percentile"] == 100.0
    assert s["best_acc"] == 1.0 and s["true_2opt_acc"] == 1.0
    # unrelated text geometry: the true matching is nothing special
    kr = screen.centred_kernel(l2(rng.standard_normal((n_cls, 16))))
    s0 = screen.matching_stats(ka, kr, n_perm=500, n_restarts=16)
    assert abs(s0["z"]) < 3 and s0["best_r"] >= s0["pearson"]


def test_preps_shapes_and_whitening():
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((200, 20)) * np.linspace(3, 0.1, 20) + 2.0).astype(np.float32)
    basis = screen.PCABasis.fit(x)
    for name in screen.AUDIO_PREPS:
        z = screen.apply_prep(x, basis, name)
        assert np.isfinite(z).all() and np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4), name
    assert screen.apply_prep(x, basis, "pca32").shape[1] == 20  # clipped to the available rank
    xc = l2(x) - basis.mean
    w = (xc @ basis.components[:8].T) / basis.std[:8]
    assert np.allclose(np.cov(w.T), np.eye(8), atol=1e-3)
    top = basis.components[:3]
    assert np.abs(screen.apply_prep(x, basis, "abtt3") @ top.T).max() < 1e-4


def test_cv_procrustes_matches_full_polar():
    """The rank-C shortcut gives the same predictions as the full d_x x d_y Procrustes of align.polar."""
    from hackatum.deprecated.align import polar

    rng = np.random.default_rng(4)
    n_cls = 5
    x, y, t, ty = _two_views(rng, n_cls, noise=0.8)
    x = l2(x)
    tc = screen.class_centroids(l2(t), ty, n_cls)
    fold = screen.stratified_folds(y, 5, 0)
    acc = screen.cv_procrustes_acc(screen.procrustes_folds(x, y, n_cls, fold), tc)
    tcn = l2(tc - tc.mean(0))
    hit = 0
    for f in range(5):
        tr, te = fold != f, fold == f
        mu = x[tr].mean(0)
        w = polar(l2(x[tr] - mu).T @ tcn[y[tr]])
        hit += ((l2(x[te] - mu) @ w @ tcn.T).argmax(1) == y[te]).sum()
    assert acc == pytest.approx(hit / len(y), abs=0.02)
    assert acc > 0.8


def test_screen_layer_rows_and_skip():
    rng = np.random.default_rng(5)
    n_cls = 5
    x, y, t, ty = _two_views(rng, n_cls)
    names = np.array([f"c{i}" for i in range(n_cls)])
    labels = names[y].copy()
    labels[:3] = ""  # unlabelled clips are ignored
    cols = screen.text_columns(t, names[ty], "enc", "set")
    preps = ("none", "center", "pca8_whiten", "abtt1")
    rows = screen.screen_layer(x, labels, cols, preps, n_perm=200)
    assert len(rows) == len(preps) * len(screen.TEXT_PREPS)
    r = rows[0]  # none x center
    assert r["oracle"] is True and r["n_classes"] == n_cls and r["n_clips"] == len(y) - 3
    assert r["kmeans_purity"] > 0.9 and r["knn1_acc"] > 0.9 and r["cv_procrustes_acc"] > 0.9
    assert r["true_rank"] == 1
    skip = {(p, "enc", "set", tp) for p in preps[:3] for tp in screen.TEXT_PREPS}
    assert {r["audio_prep"] for r in screen.screen_layer(x, labels, cols, preps, skip, n_perm=200)} == {"abtt1"}


def test_run_dataset_discovers_cache_and_resumes(tmp_path, monkeypatch):
    from hackatum import cache, manifest, paths

    monkeypatch.setattr(paths, "EMBEDDINGS", tmp_path / "emb")
    monkeypatch.setattr(cache, "EMBEDDINGS", tmp_path / "emb")
    monkeypatch.setattr(paths, "MANIFESTS", tmp_path / "manifests")
    monkeypatch.setattr(manifest, "MANIFESTS", tmp_path / "manifests")
    rng = np.random.default_rng(6)
    n_cls = 4
    x, y, t, ty = _two_views(rng, n_cls, n_per=20)
    names = np.array([f"c{i}" for i in range(n_cls)])
    ids = [f"clip{i}" for i in range(len(y))]
    manifest.save(pd.DataFrame({
        "clip_id": ids, "dataset": "toy", "audio_path": "", "sample_rate": 16000, "duration_s": 1.0, "source": "",
        "species": "", "call_type": names[y], "caller_id": "",
        "split": ["heldout" if i % 10 == 0 else "fit" for i in range(len(y))]}), "toy")
    cache.save_audio("toy", "encA", "resample", {1: x, 2: x[:, ::-1].copy()}, ids, {})
    texts = pd.DataFrame({"text_id": [f"t{i}" for i in range(len(ty))], "text": "x", "label_level": "call_type",
                          "label": names[ty], "template": ""})
    cache.save_text("toy", "encT", "set1", t, texts, {})

    assert screen.discover_datasets() == ["toy"]
    assert screen.discover_audio("toy") == [("encA", "resample", 1, False), ("encA", "resample", 2, True)]
    out = tmp_path / "screen"
    kw = dict(preps=("none", "center"), n_perm=100, log=lambda m: None)
    assert screen.run_dataset("toy", out, layers=[1], **kw) == 4
    assert screen.run_dataset("toy", out, **kw) == 4  # only layer 2 is new
    assert screen.run_dataset("toy", out, **kw) == 0
    df = pd.read_csv(out / "toy.csv")
    assert list(df.columns) == list(screen.COLUMNS) and len(df) == 8 and df["oracle"].all()
    assert (df["n_clips"] == (np.arange(len(y)) % 10 != 0).sum()).all()
    assert not df.duplicated(list(screen.KEY)).any()
    top = screen.summary(out, top=3)["toy"]
    assert len(top) == 3 and top["z"].is_monotonic_decreasing
