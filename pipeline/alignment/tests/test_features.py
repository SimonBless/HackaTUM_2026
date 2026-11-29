"""features.py: resolving, checking, normalising and concatenating sources (PRD 3.1-3.3)."""

import numpy as np
import pandas as pd
import pytest

from alignment_pipeline.features import FeatureSource, load_side, resolve, resolve_side


def src(dataset, unit="whole", model="m", layer="default", modality="audio"):
    return FeatureSource(modality, dataset, unit, model, layer)


def test_sources_are_sorted_and_concatenated_with_their_rows(make_source):
    rng = np.random.default_rng(0)
    xa, xb = rng.standard_normal((5, 4)), rng.standard_normal((3, 4))
    make_source("audio", "zz", "whole", "m", {1: xa})
    make_source("audio", "aa", "whole", "m", {1: xb})
    side = load_side(resolve_side([src("zz"), src("aa")]))
    assert side.X.shape == (8, 4) and side.X.dtype == np.float32
    np.testing.assert_allclose(side.X[:3], xb / np.linalg.norm(xb, axis=1, keepdims=True), atol=2e-3)
    np.testing.assert_allclose(np.linalg.norm(side.X, axis=1), 1, atol=1e-5)
    assert side.rows["dataset"].tolist() == ["aa"] * 3 + ["zz"] * 5
    assert side.rows["source"].tolist() == [0] * 3 + [1] * 5
    assert side.rows["row"].tolist() == [0, 1, 2, 0, 1, 2, 3, 4]
    assert side.rows["key"].tolist()[:2] == ["aa-0", "aa-1"]
    assert list(side.rows.columns) == ["source", "dataset", "unit", "row", "key"]


def test_order_of_listing_does_not_matter(make_source):
    rng = np.random.default_rng(1)
    make_source("audio", "b", "whole", "m", {1: rng.standard_normal((4, 3))})
    make_source("audio", "a", "1s", "m", {1: rng.standard_normal((6, 3))})
    make_source("audio", "a", "whole", "m", {1: rng.standard_normal((2, 3))})
    one = load_side(resolve_side([src("b"), src("a", "whole"), src("a", "1s")]))
    two = load_side(resolve_side([src("a", "1s"), src("b"), src("a", "whole")]))
    np.testing.assert_array_equal(one.X, two.X)
    pd.testing.assert_frame_equal(one.rows, two.rows)
    assert [(r.source.dataset, r.source.unit) for r in one.sources] == [("a", "1s"), ("a", "whole"), ("b", "whole")]


def test_only_row_and_key_are_needed(make_source):
    table = pd.DataFrame({"row": np.arange(3), "key": ["k0", "k1", "k2"]})
    make_source("audio", "d", "whole", "m", {1: np.ones((3, 2))}, row_table=table)
    side = load_side(resolve_side([src("d")]))
    assert side.rows["key"].tolist() == ["k0", "k1", "k2"]


def test_key_column_is_optional(make_source):
    make_source("audio", "d", "whole", "m", {1: np.ones((3, 2))}, row_table=pd.DataFrame({"row": np.arange(3)}))
    side = load_side(resolve_side([src("d")]))
    assert side.rows["key"].tolist() == [None, None, None]


def test_missing_keys_become_none_and_numbers_become_strings(make_source):
    table = pd.DataFrame({"row": np.arange(3), "key": pd.array([7, None, 9], dtype="Int64")})
    make_source("audio", "d", "whole", "m", {1: np.ones((3, 2))}, row_table=table)
    assert load_side(resolve_side([src("d")])).rows["key"].tolist() == ["7", None, "9"]


def test_label_columns_are_not_read(make_source, monkeypatch):
    import pyarrow.parquet as pq

    make_source("audio", "d", "whole", "m", {1: np.ones((3, 2))})
    calls = []
    original = pq.read_table
    monkeypatch.setattr(pq, "read_table", lambda path, columns=None, **kw: calls.append(columns) or original(
        path, columns=columns, **kw))
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: pytest.fail("row tables must be read column by column"))
    load_side(resolve_side([src("d")]))
    assert calls == [["row", "key"]]


@pytest.mark.parametrize("layer, expected", [("default", 2), ("last", 3), (1, 1), ("1", 1)])
def test_layer_resolution(make_source, layer, expected):
    x = np.ones((2, 2))
    make_source("audio", "d", "whole", "m", {1: x, 2: 2 * x, 3: 3 * x}, default_layer=2, last_layer=3)
    r = resolve(src("d", layer=layer))
    assert r.layer == expected and r.layer_path.name == f"layer_{expected:02d}.npy"


def test_layer_that_is_not_stored_is_refused(make_source):
    make_source("audio", "d", "whole", "m", {1: np.ones((2, 2))})
    with pytest.raises(ValueError, match="layer 5 is not stored"):
        resolve(src("d", layer=5))


@pytest.mark.parametrize("layer", [True, -1, 1.5, "first", None])
def test_bad_layer_values_are_refused(layer):
    with pytest.raises(ValueError, match="layer"):
        src("d", layer=layer)


@pytest.mark.parametrize("bad", ["a-b", "a.b", "a+b", "a__b", "_a", "a_", "", "a b", "ä"])
def test_names_that_would_break_the_alignment_name_are_refused(bad):
    with pytest.raises(ValueError, match="not allowed"):
        src(bad)
    with pytest.raises(ValueError, match="not allowed"):
        src("d", unit=bad)
    with pytest.raises(ValueError, match="not allowed"):
        src("d", model=bad)


def test_text_sources_use_texts_parquet_and_the_text_as_key(make_source):
    make_source("text", "zf", "labels", "qwen", {36: np.ones((2, 4))})
    side = load_side(resolve_side([FeatureSource("text", "zf", "labels", "qwen", "default")]))
    assert side.rows["key"].tolist() == ["zf text 0", "zf text 1"]
    assert side.sources[0].row_table_path.name == "texts.parquet"


def test_text_without_texts_parquet_is_refused(make_source, roots):
    make_source("text", "zf", "labels", "qwen", {1: np.ones((2, 4))})
    (roots.store / "text" / "zf" / "labels" / "texts.parquet").rename(
        roots.store / "text" / "zf" / "labels" / "windows.parquet")
    with pytest.raises(FileNotFoundError, match="texts.parquet"):
        resolve(FeatureSource("text", "zf", "labels", "qwen", 1))


def test_unknown_modality_is_refused():
    with pytest.raises(ValueError, match="modality"):
        src("d", modality="video")


def test_mixed_models_layers_and_dims_are_refused(make_source):
    x = np.ones((2, 4))
    make_source("audio", "a", "whole", "m", {1: x, 2: x}, default_layer=1)
    make_source("audio", "b", "whole", "m", {1: x, 2: x}, default_layer=2)
    make_source("audio", "c", "whole", "other", {1: x})
    make_source("audio", "e", "whole", "m", {1: np.ones((2, 5))})
    make_source("text", "b", "whole", "m", {1: x})
    with pytest.raises(ValueError, match="same model"):
        resolve_side([src("a", layer=1), src("c", model="other", layer=1)])
    with pytest.raises(ValueError, match="same layer"):
        resolve_side([src("a"), src("b")])  # 'default' resolves differently
    with pytest.raises(ValueError, match="dimension mismatch"):
        resolve_side([src("a", layer=1), src("e", layer=1)])
    with pytest.raises(ValueError, match="same modality"):
        resolve_side([src("a", layer=1), FeatureSource("text", "b", "whole", "m", 1)])


def test_duplicate_sources_are_refused(make_source):
    make_source("audio", "a", "whole", "m", {1: np.ones((2, 2))})
    with pytest.raises(ValueError, match="listed twice"):
        resolve_side([src("a"), src("a")])


def test_empty_side_is_refused():
    with pytest.raises(ValueError, match="at least one source"):
        resolve_side([])


def test_unfinished_store_entry_is_refused(make_source, roots):
    model_dir = make_source("audio", "a", "whole", "m", {1: np.ones((2, 2))})
    model_dir.rename(model_dir.with_name("m.partial"))
    with pytest.raises(ValueError, match="unfinished"):
        resolve(src("a"))


def test_missing_source_is_refused(roots):
    with pytest.raises(FileNotFoundError):
        resolve(src("nothing"))


def test_row_table_must_match_the_array(make_source):
    make_source("audio", "a", "whole", "m", {1: np.ones((3, 2))},
                row_table=pd.DataFrame({"row": [0, 2, 1], "key": list("abc")}))
    with pytest.raises(ValueError, match="not 0..n-1"):
        load_side(resolve_side([src("a")]))
    make_source("audio", "b", "whole", "m", {1: np.ones((3, 2))}, row_table=pd.DataFrame({"row": [0, 1]}))
    with pytest.raises(ValueError, match="row table has 2 rows"):
        load_side(resolve_side([src("b")]))
    make_source("audio", "c", "whole", "m", {1: np.ones((3, 2))}, row_table=pd.DataFrame({"key": list("abc")}))
    with pytest.raises(ValueError, match="no 'row' column"):
        load_side(resolve_side([src("c")]))


def test_meta_must_match_the_array(make_source):
    make_source("audio", "a", "whole", "m", {1: np.ones((3, 2))}, meta={"n_windows": 4})
    with pytest.raises(ValueError, match="meta.json says 4 rows"):
        resolve(src("a"))
    make_source("audio", "b", "whole", "m", {1: np.ones((3, 2))}, meta={"dims": {"1": 7}})
    with pytest.raises(ValueError, match="dim 7"):
        resolve(src("b"))


def test_large_float16_values_do_not_overflow(make_source):
    make_source("audio", "a", "whole", "m", {1: np.full((2, 8), 30000.0)})  # squares overflow float16
    side = load_side(resolve_side([src("a")]))
    np.testing.assert_allclose(np.linalg.norm(side.X, axis=1), 1, atol=1e-5)


def test_non_finite_rows_are_refused(make_source):
    x = np.ones((3, 2))
    x[1, 0] = np.nan
    make_source("audio", "a", "whole", "m", {1: x})
    with pytest.raises(ValueError, match="NaN or inf"):
        load_side(resolve_side([src("a")]))


def test_zero_rows_are_counted_and_stay_zero(make_source):
    x = np.ones((3, 2))
    x[2] = 0
    make_source("audio", "a", "whole", "m", {1: x})
    side = load_side(resolve_side([src("a")]))
    assert side.n_zero_rows == 1 and not side.X[2].any()


def test_chunked_reading_gives_the_same_result(make_source):
    x = np.random.default_rng(2).standard_normal((50, 3))
    make_source("audio", "a", "whole", "m", {1: x})
    resolved = resolve_side([src("a")])
    np.testing.assert_array_equal(load_side(resolved, chunk_rows=7).X, load_side(resolved).X)
