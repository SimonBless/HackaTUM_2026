"""CPU tests for the bag-of-words builder (pipeline/preprocessing/scripts/build_bow_lists.py)."""

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_bow_lists.py"
_spec = importlib.util.spec_from_file_location("build_bow_lists", _SCRIPT)
bow = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bow)


def test_merge_alternates_dedups_and_fills_up():
    out = bow.merge(["a", "c1"], ["c1", "c2", "c3", "c4"], ["s1"])
    assert out == ["a", "c1", "s1", "c2", "c3", "c4"]


def test_generated_lists_are_up_to_date():
    stale = [p for p, text in bow.build().items() if not p.exists() or p.read_text() != text]
    assert not stale, f"run build_bow_lists.py: {stale}"


def test_lists_are_nested_and_start_with_labels():
    files = bow.build()
    for d in {p.parent for p in files}:
        labels = bow.read_list(d / "labels.yaml")
        lists = {n: bow.read_list(d / f"words_{n}.yaml") for n in bow.SIZES}
        assert lists[bow.SIZES[0]][: len(labels)] == labels
        for n in bow.SIZES:
            assert len(lists[n]) == n
            assert lists[n] == lists[bow.SIZES[-1]][:n]
            assert all(len(w.split()) <= 2 for w in lists[n]), d.name


def test_format_item_round_trips_yaml_specials():
    for w in ["yes", "no", "on", "take-off", "all clear"]:
        path_text = bow.format_item(w)
        assert path_text.startswith("- ")
        item = path_text[2:].strip()
        if item[0] == '"':
            item = item[1:-1]
        assert item == w
    assert bow.format_item("yes") == '- "yes"\n'


# ---------------------------------------------------------------------------------- checkpointed generative pooling
def test_embed_checkpointed_resumes_after_a_crash(tmp_path):
    import importlib.util

    import numpy as np
    import pytest

    from hackatum.paths import REPO_ROOT
    spec = importlib.util.spec_from_file_location(
        "etl", REPO_ROOT / "pipeline" / "preprocessing" / "scripts" / "embed_text_layers.py")
    etl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(etl)
    texts = [f"text {i}" for i in range(10)]
    calls = []

    def fn(part):  # fake encoder: [2 layers, n, 3], value = text index
        calls.append(len(part))
        idx = np.array([int(t.split()[1]) for t in part], dtype=np.float32)
        return np.stack([np.tile(idx[:, None], 3), -np.tile(idx[:, None], 3)]), {
            "generated_tokens": {"min": 1, "max": 2, "mean": 1.5, "share_at_limit": 0.0}, "n": len(part)}

    full, _ = etl.embed_checkpointed(fn, texts, tmp_path / "a", chunk=4, key={"k": 1})

    crashed = []

    def crash_on_third(part):
        if len(crashed) == 2:
            raise RuntimeError("simulated time limit")
        crashed.append(1)
        return fn(part)
    with pytest.raises(RuntimeError):
        etl.embed_checkpointed(crash_on_third, texts, tmp_path / "b", chunk=4, key={"k": 1})
    calls.clear()
    resumed, stats = etl.embed_checkpointed(fn, texts, tmp_path / "b", chunk=4, key={"k": 1})
    assert calls == [2]  # only the last chunk (texts 8-9) was recomputed
    assert np.array_equal(resumed, full) and resumed.shape == (2, 10, 3)
    assert etl.merge_gen_stats(stats)["generated_tokens"]["mean"] == 1.5
    calls.clear()
    etl.embed_checkpointed(fn, texts, tmp_path / "b", chunk=4, key={"k": 2})  # changed settings: start over
    assert calls == [4, 4, 2]
