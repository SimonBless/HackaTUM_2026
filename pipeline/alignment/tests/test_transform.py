"""transform.py: applying and loading a stored alignment (PRD 5.2, 6). No torch needed."""

import ast
from pathlib import Path

import numpy as np
import pytest

from align_helpers import random_rotation
from alignment_pipeline.transform import Alignment, finished_seeds


def l2(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def make(d_a=6, d_b=6, proj=False, seed=0):
    rng = np.random.default_rng(seed)
    if proj:
        d_raw = d_a + 3
        comps = random_rotation(d_a, d_raw, seed)
        return Alignment(random_rotation(d_a, d_b, seed + 1), rng.standard_normal(d_a) * 0.1,
                         rng.standard_normal(d_b) * 0.1, rng.standard_normal(d_raw) * 0.1, comps)
    return Alignment(random_rotation(d_a, d_b, seed + 1), rng.standard_normal(d_a) * 0.1, rng.standard_normal(d_b) * 0.1)


def test_transform_follows_the_documented_formula():
    al = make(proj=True)
    x = np.random.default_rng(3).standard_normal((5, al.d_a))
    z = (l2(x) - al.proj_a_mean) @ al.proj_a_components.T
    np.testing.assert_allclose(al.transform_a(x), l2(z - al.mean_a) @ al.weight, atol=1e-6)
    y = np.random.default_rng(4).standard_normal((4, al.d_b))
    np.testing.assert_allclose(al.transform_b(y), l2(l2(y) - al.mean_b), atol=1e-6)


def test_outputs_have_unit_length_and_cosine_is_the_inner_product():
    al = make(4, 7)
    za = al.transform_a(np.random.default_rng(0).standard_normal((10, 4)))
    zb = al.transform_b(np.random.default_rng(1).standard_normal((10, 7)))
    np.testing.assert_allclose(np.linalg.norm(za, axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(zb, axis=1), 1, atol=1e-5)


def test_single_rows_float16_and_dimension_checks():
    al = make()
    x = np.random.default_rng(0).standard_normal((3, 6))
    np.testing.assert_allclose(al.transform_a(x[0]), al.transform_a(x)[0], atol=1e-6)
    assert al.transform_a(x.astype(np.float16)).dtype == np.float32
    with pytest.raises(ValueError, match="dimension 6"):
        al.transform_a(np.ones((2, 5)))
    with pytest.raises(ValueError, match="dimension 6"):
        al.transform_b(np.ones((2, 2, 6)))


def test_inconsistent_arrays_are_refused():
    with pytest.raises(ValueError):
        Alignment(np.eye(3), np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError):
        Alignment(np.eye(3), np.zeros(3), np.zeros(3), np.zeros(4), None)
    with pytest.raises(ValueError):
        Alignment(np.eye(3), np.zeros(3), np.zeros(3), np.zeros(4), np.zeros((3, 5)))


@pytest.mark.parametrize("proj", [False, True])
def test_save_and_load_change_nothing(tmp_path, proj):
    al = make(proj=proj)
    seed_dir = tmp_path / "name" / "seed_5"
    seed_dir.mkdir(parents=True)
    al.save_arrays(seed_dir)
    back = Alignment.load(seed_dir)
    x = np.random.default_rng(0).standard_normal((4, al.d_a))
    np.testing.assert_array_equal(back.transform_a(x), al.transform_a(x))
    assert (back.proj_a_mean is None) == (not proj)


def test_load_by_name_and_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("HK_ALIGNMENTS", str(tmp_path))
    for seed in (1, 2):
        (tmp_path / "nm" / f"seed_{seed}").mkdir(parents=True)
        make(seed=seed).save_arrays(tmp_path / "nm" / f"seed_{seed}")
    partial = tmp_path / "nm" / "seed_3.partial-host-1"
    partial.mkdir()
    make().save_arrays(partial)
    assert finished_seeds(tmp_path / "nm") == [1, 2]
    assert finished_seeds("nm") == [1, 2]  # by name, under HK_ALIGNMENTS
    assert finished_seeds("nm", root=tmp_path / "elsewhere") == []
    assert Alignment.load("nm", seed=2).path == tmp_path / "nm" / "seed_2"
    with pytest.raises(ValueError, match="pass seed"):
        Alignment.load("nm")
    with pytest.raises(ValueError, match="unfinished"):
        Alignment.load(partial)
    with pytest.raises(FileNotFoundError):
        Alignment.load("nm", seed=9)
    (tmp_path / "one" / "seed_4").mkdir(parents=True)
    make().save_arrays(tmp_path / "one" / "seed_4")
    assert Alignment.load("one").path.name == "seed_4"
    assert Alignment.load(tmp_path / "one").path.name == "seed_4"


def test_transform_module_needs_only_numpy():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "alignment_pipeline" / "transform.py").read_text())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert imported <= {"__future__", "json", "os", "dataclasses", "pathlib", "numpy"}
