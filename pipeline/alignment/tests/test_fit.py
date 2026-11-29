"""fit.py: one GeoWarP fit, the optional PCA of side A, and agreement with the aligner's own transform (PRD 4, 9)."""

import numpy as np
import pytest
import torch

from align_helpers import clustered, random_rotation
from alignment_pipeline.features import l2_rows
from alignment_pipeline.fit import fit_geowarp, pca_projection, prepare_a, project

PLANTED = {"num_clusters": 12, "num_restarts": 5, "batch_size": 1000, "num_iterations": 10}


def planted(d_x=16, d_y=24, n=4000, seed=0, noise=0.02):
    """X and Y = X R + noise, as unordered disjoint halves; plus held-out partners for checking."""
    x = clustered(n, d_x, seed, centers=12)
    rotation = random_rotation(d_x, d_y, seed + 1)
    y = x @ rotation + noise * np.random.default_rng(seed + 2).standard_normal((n, d_y)).astype(np.float32)
    order = np.random.default_rng(seed + 3).permutation(n)
    fit_x, fit_y, held = order[: n // 3], order[n // 3 : 2 * n // 3], order[2 * n // 3 :]
    return l2_rows(x[fit_x]), l2_rows(y[fit_y]), x[held], y[held]


def mean_partner_cosine(alignment, x_held, y_held):
    return float((alignment.transform_a(x_held) * alignment.transform_b(y_held)).sum(1).mean())


def test_recovers_a_planted_map_from_disjoint_sets():
    x, y, xh, yh = planted()
    result = fit_geowarp(x, y, PLANTED, seed=3)
    w = result.alignment.weight
    np.testing.assert_allclose(w @ w.T, np.eye(16), atol=1e-5)
    assert mean_partner_cosine(result.alignment, xh, yh) > 0.95
    assert not result.info["projection_applied"]


def test_same_seed_gives_the_same_weight_and_another_seed_a_different_one():
    x, y, *_ = planted(n=1500)
    first = fit_geowarp(x, y, PLANTED, seed=1).alignment.weight
    second = fit_geowarp(x, y, PLANTED, seed=1).alignment.weight
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(fit_geowarp(x, y, PLANTED, seed=2).alignment.weight, first)


def test_stored_map_equals_the_aligners_own_transform_without_pca():
    x, y, xh, _ = planted(n=1500)
    result = fit_geowarp(x, y, PLANTED, seed=0)
    own = result.aligner.transform(torch.from_numpy(l2_rows(xh))).numpy()
    np.testing.assert_allclose(result.alignment.transform_a(xh), own, atol=1e-5)


def test_wider_side_a_is_reduced_by_pca_and_matches_the_aligner():
    y, x, yh, xh = planted(d_x=16, d_y=24, n=3000)  # A is the 24-d side, B the 16-d side
    result = fit_geowarp(x, y, PLANTED, seed=0)
    al = result.alignment
    assert result.info["projection_applied"] and result.info["d_a_mapped"] == 16
    assert al.proj_a_components.shape == (16, 24) and al.weight.shape == (16, 16)
    projected = (l2_rows(xh) - al.proj_a_mean) @ al.proj_a_components.T
    own = result.aligner.transform(torch.from_numpy(projected.astype(np.float32))).numpy()
    np.testing.assert_allclose(al.transform_a(xh), own, atol=1e-5)
    # the stored projection is the one the fit used: the aligner's mean is the mean of the projected training rows
    stored_projection_of_training = (x - al.proj_a_mean) @ al.proj_a_components.T
    np.testing.assert_allclose(stored_projection_of_training.mean(0), al.mean_a, atol=1e-6)
    assert mean_partner_cosine(al, xh, yh) > 0.9


def test_a_prepared_side_gives_the_same_fit_and_is_checked():
    y, x, *_ = planted(d_x=16, d_y=24, n=1500)
    prepared = prepare_a(x, 16)
    np.testing.assert_array_equal(fit_geowarp(x, y, PLANTED, 0, prepared=prepared).alignment.weight,
                                  fit_geowarp(x, y, PLANTED, 0).alignment.weight)
    with pytest.raises(ValueError, match="does not belong"):
        fit_geowarp(x[:-1], y, PLANTED, 0, prepared=prepared)


def test_pca_does_not_depend_on_the_callers_thread_count():
    x = l2_rows(clustered(2000, 64, 0))
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = pca_projection(x, 32)
        x_one = project(x, *one)
        torch.set_num_threads(8)
        eight = pca_projection(x, 32)
        x_eight = project(x, *eight)
    finally:
        torch.set_num_threads(previous)
    np.testing.assert_array_equal(one[1], eight[1])
    np.testing.assert_array_equal(x_one, x_eight)


def test_num_clusters_is_capped_by_the_smaller_side_and_the_batch():
    rng = np.random.default_rng(0)
    x, y = l2_rows(rng.standard_normal((10, 4))), l2_rows(rng.standard_normal((25, 4)))
    result = fit_geowarp(x, y, {"num_clusters": 30, "num_restarts": 1, "batch_size": 100, "num_iterations": 1}, 0)
    assert result.info["effective_num_clusters"] == 10
    assert "num_clusters 30 capped to 10: side A has 10 rows" in result.info["warnings"]
    x = l2_rows(rng.standard_normal((50, 4)))
    result = fit_geowarp(x, x, {"num_clusters": 30, "num_restarts": 1, "batch_size": 6, "num_iterations": 1}, 0)
    assert result.info["effective_num_clusters"] == 6
    assert "num_clusters 30 capped to 6: batch_size is 6" in result.info["warnings"]


def test_fewer_pairs_than_dimensions_is_flagged():
    rng = np.random.default_rng(0)
    x, y = l2_rows(rng.standard_normal((40, 16))), l2_rows(rng.standard_normal((12, 32)))
    result = fit_geowarp(x, y, {"num_clusters": 4, "num_restarts": 1, "batch_size": 100, "num_iterations": 1}, 0)
    assert result.info["pairs_per_step"] == 12 and "underdetermined" in result.info["warnings"][0]
    x = l2_rows(rng.standard_normal((40, 4)))
    assert fit_geowarp(x, x, {"num_clusters": 4, "num_restarts": 1, "batch_size": 100, "num_iterations": 1},
                       0).info["warnings"] == []


def test_too_few_rows_are_refused():
    with pytest.raises(ValueError, match="at least 2 rows"):
        fit_geowarp(np.ones((1, 3), np.float32), np.ones((5, 3), np.float32), PLANTED, 0)


def test_pca_is_capped_at_the_rank_and_has_fixed_signs():
    x = l2_rows(np.random.default_rng(0).standard_normal((5, 10)))
    mean, comps = pca_projection(x, 8)
    assert comps.shape == (4, 10)  # 5 centred points span 4 directions
    np.testing.assert_allclose(comps @ comps.T, np.eye(4), atol=1e-5)
    biggest = comps[np.arange(4), np.abs(comps).argmax(1)]
    assert (biggest > 0).all()
    np.testing.assert_allclose(mean, x.mean(0), atol=1e-6)


def test_pca_of_identical_rows_is_refused():
    with pytest.raises(ValueError, match="no variance"):
        pca_projection(np.ones((4, 3), np.float32), 2)


def test_pca_chunking_does_not_change_the_basis():
    x = l2_rows(np.random.default_rng(1).standard_normal((300, 12)))
    np.testing.assert_allclose(pca_projection(x, 6, chunk_rows=17)[1], pca_projection(x, 6)[1], atol=1e-5)
