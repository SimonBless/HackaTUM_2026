"""CPU-only tests of the data side of the audio GeoWarP reproduction (src/hackatum/rosetta_audio.py)."""

import numpy as np
import pandas as pd
import pytest
import torch

ra = pytest.importorskip("hackatum.rosetta_audio")  # needs the vendored unpaired-rosetta on the path (hk-align env)


def _items():
    return pd.DataFrame({"clip_id": [f"c{i}" for i in range(6)], "label": ["a", "a", "a", "b", "b", "b"],
                         "part": ["train"] * 4 + ["val"] * 2})


def test_class_pool_gives_distinct_texts_of_the_right_class():
    texts = pd.DataFrame({"label": ["a"] * 4 + ["b"] * 3, "text": list("ABCDEFG")})
    rows = ra.item_text_rows(_items(), texts, {"assign": "class_pool", "texts_per_item": 1, "seed": 0})
    labels = texts["label"].to_numpy()
    assert [labels[r[0]] for r in rows] == list(_items()["label"])
    assert len({r[0] for r in rows}) == 6  # pools are large enough, so no text is reused
    again = ra.item_text_rows(_items(), texts, {"assign": "class_pool", "texts_per_item": 1, "seed": 0})
    assert rows == again  # deterministic


def test_class_pool_cycles_when_the_pool_is_small_and_by_item_groups():
    texts = pd.DataFrame({"label": ["a", "b"], "text": ["x", "y"]})
    rows = ra.item_text_rows(_items(), texts, {"assign": "class_pool", "texts_per_item": 2})
    assert all(r == [0, 0] for r in rows[:3]) and all(r == [1, 1] for r in rows[3:])
    caps = pd.DataFrame({"item_id": ["c0", "c0", "c1"] + [f"c{i}" for i in range(2, 6)], "text": list("ABCDEFG")})
    rows = ra.item_text_rows(_items(), caps, {"assign": "by_item", "texts_per_item": 0})
    assert rows[0] == [0, 1] and rows[1] == [2]


def test_padded_matches_the_paper_format():
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    one = ra.padded(x, [[0], [2]])
    assert one.shape == (2, 3)
    many = ra.padded(x, [[0, 1], [3]])
    assert many.shape == (2, 2, 3) and torch.isnan(many[1, 1]).all()
    from unpaired_rosetta.embeddings import reduce_texts
    red = reduce_texts(many)
    assert torch.allclose(red.norm(dim=1), torch.ones(2))
