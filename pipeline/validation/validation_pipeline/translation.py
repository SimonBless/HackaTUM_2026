"""Validation by translation (V2 in this stage's AGENTS.md): a projection turns a recording into words, a judge reads them.

The embedding-space test of this stage asks "is the projected audio nearest to the right class name". This one asks
what a person would ask of a translator: cut a recording into windows, project every window into the text space,
write down the nearest word of a vocabulary for each, and let a language model that does not know the recording's
label say how close the resulting sentence is to each behaviour class. NumPy only; the judge is called elsewhere.

    sims      [n_windows, n_words]   cosine of project_audio(window) and project_text(word)
    sentence  nearest word per window, in time order, joined by spaces
    scores    [n_recordings, n_classes]   the judge's 0..10 closeness of a sentence to every class (label never shown)

The vocabulary is the list of words the projection was fitted on unless another one is given. It is a list to
translate into, not the benchmark's class names: those are only shown to the judge (root AGENTS.md D7 still holds).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import store
from .projection import projection_dir

SCALE = (0, 10)  # the judge's closeness scale


# ------------------------------------------------------------------ vocabulary and decoding
def fit_vocabulary(name_or_path) -> tuple[list[str], np.ndarray, dict]:
    """The words the projection was fitted on, with their raw embeddings (the text layer of the projection)."""
    base = projection_dir(name_or_path)
    side = json.loads((base / "projection.json").read_text())["b"]
    words, arrays, sources = [], [], []
    for s in side["sources"]:
        unit = store.store_root() / "text" / s["dataset"] / s["unit"]
        layer = unit / s["model"] / f"layer_{int(s['layer']):02d}.npy"
        table = pd.read_parquet(unit / "texts.parquet")
        x = np.asarray(np.load(layer), dtype=np.float32)
        if len(table) != len(x):
            raise ValueError(f"{layer}: {len(x)} rows, {unit / 'texts.parquet'} has {len(table)}")
        words += [str(t) for t in table[s.get("key_column", "text")]]
        arrays.append(x)
        sources.append({"dataset": s["dataset"], "list": s["unit"], "model": s["model"], "layer": int(s["layer"]),
                        "n_words": len(x)})
    if len(set(words)) != len(words):
        raise ValueError(f"{base.name}: the fit vocabulary lists a word twice")
    return words, np.concatenate(arrays), {"kind": "the words the projection was fitted on", "sources": sources}


def centre(sims: np.ndarray) -> np.ndarray:
    """Per word: subtract its mean similarity over all windows and divide by its spread (no labels used).

    A map that is far from perfect puts a few words near everything ("hubs"), so the plain nearest word is the same
    for most windows. Centring asks instead which word is unusually near this window.
    """
    return (sims - sims.mean(axis=0, keepdims=True)) / np.maximum(sims.std(axis=0, keepdims=True), 1e-8)


def top_words(sims: np.ndarray, k: int) -> np.ndarray:
    """Indices ``[n, k]`` of the k highest columns per row, best first; ties go to the lower index."""
    return np.argsort(-sims, axis=1, kind="stable")[:, :k]


def sentence(words: list[str]) -> str:
    return " ".join(words)


# ------------------------------------------------------------------ the judge's prompt and answer
SYSTEM = ("You are a careful judge in a study of animal communication. A machine translated a recording of {subject} "
          "into English words: {unit_text}, in time order. The translation may be good, poor or meaningless. "
          "You are not told what the animals were doing.")
USER = ("Translation: \"{sentence}\"\n\n"
        "Field observers describe the behaviour of the animals during a recording with one of these states:\n{states}\n\n"
        "For each state, rate how close the translation is in meaning to that state, from 0 (unrelated) to 10 "
        "(clearly describes it). Judge only the meaning of the words. Different states may get the same score.\n"
        "Answer with JSON only: {{\"scores\": {{\"<state>\": <number>, ...}}}} with every state exactly as written.")


def class_order(text: str, classes: list[str]) -> list[str]:
    """The order in which the classes are shown: shuffled, but fixed by the sentence, so equal sentences share a call."""
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    return [classes[i] for i in np.random.default_rng(seed).permutation(len(classes))]


def build_prompt(text: str, classes: list[str], subject: str, unit_text: str) -> tuple[str, str]:
    """System and user message. Nothing about the recording but its translation goes in: no label, no key."""
    states = "\n".join(f"- {c}" for c in class_order(text, classes))
    return SYSTEM.format(subject=subject, unit_text=unit_text), USER.format(sentence=text, states=states)


def prompt_id(model: str, system: str, user: str) -> str:
    return hashlib.sha256(json.dumps([model, system, user]).encode()).hexdigest()[:24]


def parse_scores(reply: str, classes: list[str]) -> list[float]:
    """The judge's scores in the order of ``classes``. Raises ValueError on anything but a complete, valid answer."""
    try:
        scores = json.loads(reply)["scores"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"not the JSON asked for: {reply[:200]!r}") from error
    if not isinstance(scores, dict) or set(scores) != set(classes):
        raise ValueError(f"states do not match: {sorted(scores) if isinstance(scores, dict) else scores!r}")
    out = [float(scores[c]) for c in classes]
    if not all(SCALE[0] <= s <= SCALE[1] for s in out):
        raise ValueError(f"score outside {SCALE}: {out}")
    return out


# ------------------------------------------------------------------ metrics on the judge's scores
def judged_metrics(scores: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    """What the judge's scores say, with every class weighing the same (the classes are far from balanced).

    ``target`` is the mean closeness to the recording's own class and ``other`` to the classes it is not; ``margin``
    is their difference. ``top1`` counts a recording when its own class has the highest score (a tie of m classes
    counts 1/m). All four are averaged per class first and then over classes, so a judge whose scores do not depend
    on the recording gets margin 0 and top-1 1/C whatever the class sizes are.
    """
    scores, y = np.asarray(scores, dtype=np.float64), np.asarray(y)
    n, c = scores.shape
    own = scores[np.arange(n), y]
    other = (scores.sum(axis=1) - own) / (c - 1)
    best = scores.max(axis=1, keepdims=True)
    credit = (scores[np.arange(n), y] == best[:, 0]) / (scores == best).sum(axis=1)
    per_class = {}
    for k, name in enumerate(classes):
        m = y == k
        if m.any():
            per_class[name] = {"n": int(m.sum()), "target": float(own[m].mean()), "other": float(other[m].mean()),
                               "margin": float((own[m] - other[m]).mean()), "top1": float(credit[m].mean())}
    mean = lambda key: float(np.mean([v[key] for v in per_class.values()]))  # noqa: E731
    return {"target": mean("target"), "other": mean("other"), "margin": mean("margin"), "top1": mean("top1"),
            "chance_top1": 1.0 / c, "n_recordings": int(n), "n_classes": int(c),
            "unweighted": {"target": float(own.mean()), "other": float(other.mean()), "top1": float(credit.mean())},
            "per_class": per_class}


def label_shuffle_p(scores: np.ndarray, y: np.ndarray, classes: list[str], n: int, rng: np.random.Generator) -> dict:
    """One-sided p of margin and top-1 against the same scores with the labels shuffled between recordings."""
    observed = judged_metrics(scores, y, classes)
    null = [judged_metrics(scores, rng.permutation(y), classes) for _ in range(n)]
    p = lambda key: float((1 + sum(v[key] >= observed[key] - 1e-12 for v in null)) / (1 + n))  # noqa: E731
    return {"n": n, "p_margin": p("margin"), "p_top1": p("top1"),
            "null_margin_std": float(np.std([v["margin"] for v in null])),
            "null_top1_mean": float(np.mean([v["top1"] for v in null]))}


def output_dir(projection: str, benchmark: str, window: str) -> Path:
    """``<HK_VALIDATION>/<projection>/_translation/<benchmark>.<window>/``."""
    return store.validation_root() / Path(str(projection)).name / "_translation" / f"{benchmark}.{window}"
