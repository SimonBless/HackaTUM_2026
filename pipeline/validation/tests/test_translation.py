"""Validation by translation: decoding, the judge's prompt and answer, and the metrics on its scores."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation_pipeline import translation as t  # noqa: E402

CLASSES = ["travelling", "foraging", "milling"]


def test_top_words_and_centre():
    sims = np.array([[0.9, 0.1, 0.2], [0.8, 0.3, 0.1], [0.7, 0.1, 0.4]])
    assert t.top_words(sims, 1)[:, 0].tolist() == [0, 0, 0]          # word 0 is near everything: a hub
    assert t.top_words(t.centre(sims), 1)[:, 0].tolist() == [0, 1, 2]  # centred: the word unusually near each row
    assert t.top_words(np.zeros((2, 3)), 2).tolist() == [[0, 1], [0, 1]]   # ties: lower index first


def test_prompt_is_blind_and_deterministic():
    system, user = t.build_prompt("swim go swim", CLASSES, "a group of dolphins", "one word for every 10-second window")
    assert t.build_prompt("swim go swim", CLASSES, "a group of dolphins", "one word for every 10-second window") == (system, user)
    assert "swim go swim" in user and all(f"- {c}" in user for c in CLASSES)
    orders = {tuple(t.class_order(s, CLASSES)) for s in map(str, range(50))}
    assert len(orders) > 1 and all(sorted(o) == sorted(CLASSES) for o in orders)   # the order varies with the sentence
    assert t.prompt_id("m", system, user) != t.prompt_id("other", system, user)


def test_parse_scores():
    reply = json.dumps({"scores": {"foraging": 2, "milling": 0, "travelling": 7.5}})
    assert t.parse_scores(reply, CLASSES) == [7.5, 2.0, 0.0]
    for bad in ("no json", json.dumps({"scores": {"foraging": 2}}), json.dumps({"scores": dict.fromkeys(CLASSES, 11)}),
                json.dumps({"other": 1})):
        with pytest.raises(ValueError):
            t.parse_scores(bad, CLASSES)


def test_metrics_do_not_reward_a_judge_that_ignores_the_recording():
    y = np.array([0] * 80 + [1] * 15 + [2] * 5)   # as unbalanced as real benchmarks
    constant = np.tile([9.0, 1.0, 1.0], (len(y), 1))   # always "travelling", the largest class
    m = t.judged_metrics(constant, y, CLASSES)
    assert m["margin"] == pytest.approx(0.0) and m["top1"] == pytest.approx(1 / 3)
    assert m["unweighted"]["top1"] == pytest.approx(0.8)   # what the unweighted number would have claimed
    tied = t.judged_metrics(np.full((len(y), 3), 5.0), y, CLASSES)
    assert tied["margin"] == pytest.approx(0.0) and tied["top1"] == pytest.approx(1 / 3)   # a tie of 3 counts 1/3
    perfect = t.judged_metrics(np.eye(3)[y] * 10, y, CLASSES)
    assert perfect["top1"] == 1.0 and perfect["margin"] == pytest.approx(10.0) and perfect["target"] == 10.0


def test_label_shuffle_p():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 120)
    good = np.eye(3)[y] * 6 + rng.random((120, 3))
    assert t.label_shuffle_p(good, y, CLASSES, 200, rng)["p_margin"] < 0.01
    assert t.label_shuffle_p(rng.random((120, 3)) * 10, y, CLASSES, 200, rng)["p_margin"] > 0.01
