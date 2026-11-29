"""naming.py and config.py: the derived name (PRD 5.1) and config validation (PRD 7)."""

import pytest

from alignment_pipeline.config import (
    GEOWARP_DEFAULTS, PAPER_SEEDS, matching_edges, parse_config, qap_seconds_estimate,
)
from alignment_pipeline.naming import MAX_SOURCES_CHARS, alignment_name, side_part, sources_part


def name(a, b, params=None, method="geowarp"):
    return alignment_name(a, b, method, params or dict(GEOWARP_DEFAULTS), "geowarp", GEOWARP_DEFAULTS)


A = ("birdmae_large", 24, [("zebra_finch", "whole"), ("meerkat", "whole")])
B = ("tm", 36, [("zebra_finch", "ts"), ("meerkat", "ts")])


def test_the_example_of_the_prd():
    assert name(A, B) == "birdmae_large.L24.meerkat-whole+zebra_finch-whole__tm.L36.meerkat-ts+zebra_finch-ts"


def test_order_does_not_change_the_name():
    reordered = (A[0], A[1], list(reversed(A[2])))
    assert name(A, B) == name(reordered, B)


def test_layers_have_two_digits_at_least():
    assert side_part("m", 3, [("d", "u")]) == "m.L03.d-u"
    assert side_part("m", 0, [("d", "u")]) == "m.L00.d-u"
    assert side_part("m", 123, [("d", "u")]) == "m.L123.d-u"


@pytest.mark.parametrize("change", [
    lambda a, b: ((a[0], 23, a[2]), b),
    lambda a, b: (("beats", a[1], a[2]), b),
    lambda a, b: ((a[0], a[1], a[2][:1]), b),
    lambda a, b: ((a[0], a[1], [("zebra_finch", "1s"), ("meerkat", "whole")]), b),
    lambda a, b: (b, a),
])
def test_any_input_change_changes_the_name(change):
    assert name(*change(A, B)) != name(A, B)


def test_default_params_have_no_suffix_and_others_do():
    assert "__geowarp-" not in name(A, B)
    other = {**GEOWARP_DEFAULTS, "num_clusters": 40}
    suffixed = name(A, B, other)
    assert suffixed.startswith(name(A, B) + "__geowarp-") and len(suffixed.split("__geowarp-")[1]) == 8
    assert name(A, B, {**GEOWARP_DEFAULTS, "num_clusters": 50}) != suffixed


def test_long_source_lists_are_hashed():
    pairs = [(f"dataset_{i:02d}", "whole") for i in range(10)]
    part = sources_part(pairs)
    assert part.startswith("10src-") and len(part) == len("10src-") + 8
    assert sources_part(list(reversed(pairs))) == part
    short = [("a", "whole")]
    assert sources_part(short) == "a-whole" and len("a-whole") <= MAX_SOURCES_CHARS


def test_too_long_names_are_refused():
    model = "m" * 120
    with pytest.raises(ValueError, match="characters"):
        name((model, 1, [("d", "u")]), (model, 1, [("d", "u")]))


def raw(**over):
    base = {
        "a": {"modality": "audio", "model": "m", "sources": [{"dataset": "d", "unit": "whole"}]},
        "b": {"modality": "text", "model": "t", "layer": 2, "sources": [{"dataset": "d", "unit": "ts"}]},
    }
    base.update(over)
    return base


def test_config_defaults():
    c = parse_config(raw())
    assert c.method == "geowarp" and c.params == GEOWARP_DEFAULTS and c.seeds == PAPER_SEEDS
    assert c.a.layer == "default" and c.b.layer == 2
    assert c.a.sources[0].modality == "audio" and c.b.sources[0].layer == 2


def test_paper_seeds_match_upstream():
    from unpaired_rosetta.randomness import SEEDS

    assert list(PAPER_SEEDS) == SEEDS


@pytest.mark.parametrize("bad, match", [
    (raw(name="x"), "derived from the inputs"),
    (raw(extra=1), "unknown keys"),
    (raw(method="procrustes"), "method"),
    (raw(params={"num_clusters": 1}), "num_clusters"),
    (raw(params={"num_clusters": True}), "num_clusters"),
    (raw(params={"lr": 1}), "unknown"),
    (raw(params=[1]), "mapping"),
    (raw(seeds=[1, 1]), "duplicates"),
    (raw(seeds=[-1]), "2\\*\\*32"),
    (raw(seeds=[2**32]), "2\\*\\*32"),
    (raw(seeds=[True]), "seeds"),
    (raw(seeds=[]), "empty"),
    (raw(seeds="all"), "seeds"),
    ({"a": raw()["a"]}, "missing keys"),
    (raw(a={"modality": "audio", "model": "m", "sources": []}), "non-empty"),
    (raw(a={"modality": "audio", "model": "m", "sources": [{"dataset": "d"}]}), "missing keys"),
    (raw(a={"modality": "audio", "model": "m", "sources": [{"dataset": "d", "unit": "u", "layer": 1}]}),
     "unknown keys"),
    (raw(a={"modality": "audio", "model": "m", "dataset": "d", "sources": [{"dataset": "d", "unit": "u"}]}),
     "unknown keys"),
    ([1, 2], "mapping"),
])
def test_bad_configs_are_refused(bad, match):
    with pytest.raises(ValueError, match=match):
        parse_config(bad)


def test_seed_forms():
    assert parse_config(raw(seeds=7)).seeds == (7,)
    assert parse_config(raw(seeds=[3, 1])).seeds == (3, 1)
    assert parse_config(raw(seeds="paper")).seeds == PAPER_SEEDS
    assert parse_config(raw(params={"num_clusters": 30})).params == GEOWARP_DEFAULTS


def test_the_default_cluster_count_is_the_papers_and_needs_no_text_side():
    assert GEOWARP_DEFAULTS["num_clusters"] == 30
    audio = {"modality": "audio", "model": "m", "sources": [{"dataset": "d", "unit": "whole"}]}
    assert parse_config(raw(b=audio)).params == GEOWARP_DEFAULTS
    with pytest.raises(ValueError, match="num_clusters"):
        parse_config(raw(params={"num_clusters": None}))


def test_matching_time_estimate_scales_from_the_nearest_measurement():
    assert qap_seconds_estimate(30) == (40.0, 98.0) and qap_seconds_estimate(75) == (5493.0, 5493.0)
    low, high = qap_seconds_estimate(60)  # nearest measured: 50
    assert low == high == pytest.approx(442 * matching_edges(60) / matching_edges(50))
    assert qap_seconds_estimate(12)[1] < 3 and qap_seconds_estimate(100)[0] > 4 * 3600
