"""Synthetic, CPU-only tests of the alignment harness: text = planted isometry of audio + noise."""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from hackatum.deprecated import align, evaluate

N_CLS, D_A, D_T = 8, 24, 48
FAST = {"num_clusters": N_CLS, "num_restarts": 3, "num_iterations": 10}


def synth(seed=0, n_per_cls=60, texts_per_cls=12, noise=0.25):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((N_CLS, D_A)) * 1.5
    q, _ = np.linalg.qr(rng.standard_normal((D_T, D_A)))  # isometry R^D_A -> R^D_T
    ya = np.repeat(np.arange(N_CLS), n_per_cls)
    X = centers[ya] + noise * rng.standard_normal((len(ya), D_A))
    yt = np.repeat(np.arange(N_CLS), texts_per_cls)
    T = (centers[yt] + noise * rng.standard_normal((len(yt), D_A))) @ q.T + 0.02 * rng.standard_normal((len(yt), D_T))
    names = np.array([f"class{c}" for c in range(N_CLS)])
    texts = pd.DataFrame({"text_id": [f"t{i}" for i in range(len(yt))], "text": [f"a {n} sound" for n in names[yt]],
                          "label_level": "species", "label": names[yt], "template": "a {X} sound"})
    return X.astype(np.float32), T.astype(np.float32), texts, names[ya]


def _acc(mapper, X, T, texts, lab, n_null=20):
    m, b = evaluate.evaluate(mapper, X, T, texts, {"species": lab}, n_null=n_null, seed=0)
    return m["species"], b


def test_geowarp_recovers_planted_rotation():
    X, T, texts, lab = synth()
    mapper = align.fit("geowarp", X, T, seed=0, **FAST)
    m, b = _acc(mapper, X, T, texts, lab)
    assert m["acc"] > 0.9 and m["cluster_acc"] > 0.9
    assert m["p_value"] < 0.05 and m["p_shuffled_acc"] < 0.05 and m["gate"]
    assert b["random_rotation"]["species"]["acc"]["mean"] < 0.4


def test_procrustes_full_and_fewpair_recover():
    X, T, texts, lab = synth()
    tmean = {c: align.l2(align.l2(T)[texts["label"].to_numpy() == c].mean(0)) for c in set(lab)}
    Yp = np.stack([tmean[c] for c in lab])
    m, _ = _acc(align.fit("procrustes_full", X, T, 0, pairs=(X, Yp)), X, T, texts, lab)
    assert m["acc"] > 0.95
    idx = np.concatenate([np.flatnonzero(lab == c)[:5] for c in sorted(set(lab))])  # 40 anchors > D_A
    m, _ = _acc(align.fit("procrustes_fewpair", X, T, 0, pairs=(X[idx], Yp[idx])), X, T, texts, lab)
    assert m["acc"] > 0.8


def test_random_rotation_is_near_chance():
    X, T, texts, lab = synth()
    accs = [_acc(align.fit("random_rotation", X, T, seed=s), X, T, texts, lab, n_null=5)[0]["acc"] for s in range(10)]
    assert abs(np.mean(accs) - 1 / N_CLS) < 0.1


def test_shuffled_text_null_is_near_chance():
    X, T, texts, lab = synth()
    mapper = align.fit("geowarp", X, T, seed=0, **FAST)
    _, b = _acc(mapper, X, T, texts, lab, n_null=30)
    assert abs(b["shuffled_text"]["species"]["acc"]["mean"] - 1 / N_CLS) < 0.1


def test_centroid_qap_recovers_permutation():
    X, T, texts, lab = synth()
    classes = sorted(set(lab))
    A = np.stack([align.l2(X)[lab == c].mean(0) for c in classes])
    B = np.stack([align.l2(T)[texts["label"].to_numpy() == c].mean(0) for c in classes])
    mapper = align.fit("centroid_qap", A, B, 0)
    assert mapper.info["permutation"] == list(range(N_CLS))
    perm = align.fit("centroid_qap", A, B, 0, solver="gw", n_init=3).info["permutation"]  # local optimiser: runs only
    assert sorted(perm) == list(range(N_CLS))


def test_dimension_mismatch_and_pair_guard():
    X, T, texts, lab = synth()
    mapper = align.fit("random_rotation", T, X, 0)  # 48-d "audio" into 24-d "text": audio is PCA-reduced
    assert mapper.weight.shape == (D_A, D_A)
    assert mapper.transform(T).shape == (len(T), D_A)
    mapper = align.fit("random_rotation", X, T, 0, pca_dim=16)
    assert mapper.weight.shape == (16, 16)
    with pytest.raises(ValueError):
        align.fit("geowarp", X, T, 0, pairs=(X, X))
    with pytest.raises(ValueError):
        align.fit("procrustes_full", X, T, 0)


@pytest.fixture
def fake_storage(tmp_path, monkeypatch):
    import hackatum.cache as cache
    import hackatum.manifest as manifest
    import hackatum.results as results

    monkeypatch.setattr(manifest, "MANIFESTS", tmp_path / "manifests")
    monkeypatch.setattr(cache, "EMBEDDINGS", tmp_path / "emb")
    monkeypatch.setattr(results, "RESULTS", tmp_path / "results")
    X, T, texts, lab = synth()
    ids = [f"c{i}" for i in range(len(X))]
    rng = np.random.default_rng(0)
    split = np.where(rng.random(len(X)) < 0.75, "fit", "heldout")
    man = pd.DataFrame({"clip_id": ids, "dataset": "toy", "audio_path": [f"/x/{i}.wav" for i in ids],
                        "sample_rate": 16000, "duration_s": 1.0, "source": "toy", "species": lab,
                        "call_type": "", "caller_id": "", "split": split})
    manifest.save(man, "toy")
    order = rng.permutation(len(X))  # cache rows in a different order than the manifest
    cache.save_audio("toy", "enc", "resample", {1: X[order] * 0.5, 4: X[order]}, [ids[i] for i in order], {})
    cache.save_text("toy", "tenc", "v1", T, texts, {})
    return tmp_path


def _script():
    from hackatum.paths import REPO_ROOT

    spec = importlib.util.spec_from_file_location("run_experiment", REPO_ROOT / "deprecated" / "scripts" / "run_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runner_end_to_end(fake_storage):
    base = ["--dataset", "toy", "--audio-encoder", "enc", "--text-encoder", "tenc", "--text-set", "v1",
            "--n-null", "25"]
    _script().main(base + ["--method", "geowarp", "--seed", "0", "1", "2", "--split", "heldout"]
                   + [f"--param={k}={v}" for k, v in FAST.items()])
    files = sorted((fake_storage / "results").glob("*.json"))
    assert len(files) == 3
    r = json.loads(files[0].read_text())
    assert r["layer"] == 4 and r["split"] == "heldout" and not r["oracle"]
    m = r["metrics"]["species"]
    assert m["acc"] > 0.9 and m["gate"] and r["gate_over_seeds"]["pass"]["species"]
    assert set(r["baselines"]) == {"random_rotation", "shuffled_text"}
    pc = pd.read_parquet(fake_storage / "results" / r["per_clip"])
    assert len(pc) == r["n_eval_clips"] and {"text_id_1", "text_3", "score_3"} <= set(pc.columns)
    assert (pc["split"] == "heldout").all() and len(pc["text_ids"][0]) == 3
    z = np.load(fake_storage / "results" / r["mapped"])
    assert z["audio"].shape[0] == len(pc) and z["text"].shape[0] == len(z["text_ids"])

    for method, extra in [("random_rotation", []), ("procrustes_full", []),
                          ("procrustes_fewpair", ["--anchors-per-class", "5"]), ("centroid_qap", [])]:
        _script().main(base + ["--method", method, "--tag", method, "--no-per-clip"] + extra)
    res = {json.loads(f.read_text())["method"]: json.loads(f.read_text()) for f in
           (fake_storage / "results").glob("*.json")}
    assert res["random_rotation"]["metrics"]["species"]["acc"] < 0.5
    assert res["procrustes_full"]["oracle"] and res["procrustes_full"]["metrics"]["species"]["acc"] > 0.95
    assert res["procrustes_fewpair"]["n_eval_clips"] == res["procrustes_full"]["n_eval_clips"] - 5 * N_CLS
    assert res["centroid_qap"]["fit_info"]["centroid_match_acc"] == 1.0


def test_fit_rejects_labels():
    X, T, texts, lab = synth()
    for bad in (texts, lab[:, None], pd.DataFrame(X)):
        with pytest.raises(TypeError):
            align.fit("random_rotation", bad, T, 0)
        with pytest.raises(TypeError):
            align.fit("random_rotation", X, bad, 0)
    with pytest.raises(TypeError):
        align.fit("random_rotation", X, T, 0, labels=lab)


def test_runner_passes_only_arrays_to_fit(fake_storage, monkeypatch):
    """Spy on align.fit inside the runner: unpaired methods get exactly two float arrays, no pairs, no labels."""
    from hackatum.deprecated import experiment

    calls = []
    real_fit = align.fit

    def spy(method, X, Y, seed=0, **kw):
        calls.append((method, X, Y, kw))
        return real_fit(method, X, Y, seed, **kw)

    monkeypatch.setattr(experiment.align, "fit", spy)
    for method in ("random_rotation", "geowarp"):
        params = FAST if method == "geowarp" else {}
        experiment.run("toy", "enc", "tenc", "v1", method, n_null=2, params=params, tag=method)
    for method, X, Y, kw in calls:
        assert isinstance(X, np.ndarray) and X.dtype.kind == "f" and isinstance(Y, np.ndarray) and Y.dtype.kind == "f"
        assert "pairs" not in kw and set(kw) <= set(FAST)


# ---------------------------------------------------------------- preprocessing options (methods v2)

def test_projection_whiten_and_remove_top():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 12)) * np.linspace(3, 0.3, 12) + 2.0
    z = align.Projection.fit(x, 6, whiten=True)(x)
    assert z.shape == (300, 6) and np.allclose(np.cov(z.T), np.eye(6), atol=1e-3)
    top = np.linalg.svd(align.l2(x) - align.l2(x).mean(0), full_matrices=False)[2][0]
    z = align.Projection.fit(x, None, remove_top=1)(x)
    assert z.shape == x.shape and np.abs(z @ top).max() < 1e-5  # top direction gone, coordinates unchanged
    p = align.Projection.fit(x, 4, remove_top=2)
    full = align.Projection.fit(x, 6)
    assert np.allclose(np.abs(p.components @ full.components[2:6].T), np.eye(4), atol=1e-4)
    assert align.Projection.fit(x, None).components is None  # default: untouched


def test_fit_preprocessing_options_recover_and_share_null_preprocessing():
    X, T, texts, lab = synth()
    for opts, shape in [({"pca_dim": 16}, (16, 16)), ({"remove_top": 1}, (D_A, D_T)),
                        ({"pca_dim_x": 10, "pca_dim_y": 12, "whiten": "x"}, (10, 12))]:
        mapper = align.fit("geowarp", X, T, seed=0, **FAST, **opts)
        assert mapper.weight.shape == shape
        m, _ = _acc(mapper, X, T, texts, lab, n_null=5)
        assert m["acc"] > 0.9, opts
        null = mapper.with_random_weight(1)
        assert null.proj_x is mapper.proj_x and null.proj_y is mapper.proj_y  # nulls: identical preprocessing
        assert all(mapper.info[k] == v for k, v in opts.items())
    assert align.fit("random_rotation", T, X, 0, whiten=True).weight.shape[0] <= D_A  # d_X <= d_Y still enforced


def test_whitening_turns_a_linear_map_into_a_rotation():
    """Text = audio through an ill-conditioned linear map: Procrustes on pairs fails raw, works after whitening."""
    rng = np.random.default_rng(0)
    X, T, texts, lab = synth()
    a = np.linalg.qr(rng.standard_normal((D_A, D_A)))[0] * np.geomspace(1, 30, D_A)
    T2 = (X @ a + 0.01 * rng.standard_normal(X.shape)).astype(np.float32)
    cos = {}
    for whiten in (False, True):
        m = align.fit("procrustes_full", X, T2, 0, pairs=(X, T2), whiten=whiten)
        cos[whiten] = float((align.l2(m.transform(X)) * align.l2(m.transform_text(T2))).sum(1).mean())
    assert cos[True] > 0.97 and cos[True] > cos[False] + 0.02, cos


def test_text_reduce_class_mean(fake_storage, monkeypatch):
    from hackatum.deprecated import experiment

    seen = []
    real_fit = align.fit
    monkeypatch.setattr(experiment.align, "fit", lambda m, X, Y, seed=0, **kw: seen.append(Y) or real_fit(m, X, Y, seed, **kw))
    r = experiment.run("toy", "enc", "tenc", "v1", "random_rotation", n_null=2, text_reduce="class_mean", save=False)
    assert seen[0].shape == (N_CLS, D_T) and r["text_reduce"] == "class_mean" and not r["oracle"]
    assert r["metrics"]["species"]["n_texts"] == N_CLS * 12  # scoring still uses every text
