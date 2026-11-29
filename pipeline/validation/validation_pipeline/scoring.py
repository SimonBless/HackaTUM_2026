"""What a (projection, benchmark) cell needs, and its two scoring modes (PRD sections 5 and 6).

    whole:    z_r = project_audio(embedding of the whole recording r)
    windows:  z_r = mean over the windows w of r of project_audio(embedding of window w)
    prediction for r = the class whose projected name is nearest to z_r

``project_audio(x) = before_weight(x) @ weight`` is linear in ``before_weight``, so the mean over windows is taken
before the weight; the result is the same and a random map (the control) can reuse it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from validation_pipeline import metrics, store
from validation_pipeline.benchmark import Benchmark, Recordings, recordings
from validation_pipeline.projection import ModelPair, Projection

WHOLE = "whole"
TOP_K = 5


@dataclass(frozen=True)
class Requirements:
    """The store entries one cell needs: audio per mode, and the class names."""

    audio: dict[str, store.Entry]  # mode -> entry; modes: "whole", "windows_<window>"
    text: store.Entry


def requirements(pair: ModelPair, benchmark: Benchmark) -> Requirements:
    audio = {WHOLE: store.Entry("audio", benchmark.dataset, WHOLE, pair.audio_model, pair.audio_layer)}
    for window in pair.fit_windows:
        if window != WHOLE:
            audio[f"windows_{window}"] = store.Entry("audio", benchmark.dataset, window, pair.audio_model,
                                                     pair.audio_layer)
    text = store.Entry("text", benchmark.name, store.CLASSES_LIST, pair.text_model, pair.text_layer)
    return Requirements(audio, text)


def benchmark_recordings(benchmark: Benchmark) -> Recordings:
    """Recordings, labels and class names. Needs only the dataset's ``whole`` row table, no embedding."""
    whole = store.Entry("audio", benchmark.dataset, WHOLE, "-", 0)
    if not whole.row_table_path.is_file():
        raise FileNotFoundError(f"benchmark {benchmark.name}: dataset {benchmark.dataset!r} has no "
                                f"{whole.row_table_path} (is it in the audio embedding store?)")
    return recordings(benchmark, store.read_rows(whole))


@dataclass
class Check:
    entry: store.Entry
    state: str
    note: str
    command: str


def check(req: Requirements, benchmark: Benchmark, classes: list[str], projection: str = "<projection>") -> list[Check]:
    """State of every needed entry, and how to create a missing one."""
    out = []
    for entry in req.audio.values():
        command = f"python pipeline/audio/scripts/submit_plan.py --datasets {entry.dataset} --models {entry.model}"
        out.append(Check(entry, store.state(entry), "", command))
    state, note = store.state(req.text), ""
    if state == store.READY:
        have = set(store.read_rows(req.text)["text"].astype(str))
        absent = [c for c in classes if c not in have]
        if absent:
            state, note = store.MISSING, f"stored class names lack {absent}: embed again with --force"
    command = (f"python pipeline/validation/scripts/embed_classes.py --projection {projection} "
               f"--benchmark {benchmark.name}   # GPU, text environment (AGENTS.md V1, step 3)")
    out.append(Check(req.text, state, note, command))
    return out


@dataclass
class Data:
    """Everything of a cell that does not depend on the seed."""

    rec: Recordings
    audio: dict[str, store.Rows]  # mode -> rows of the audio embedding, read in chunks
    recording_of: dict[str, np.ndarray]  # mode -> index of the recording of each row
    text: np.ndarray  # [C, d_B] raw embeddings of the class names, in the order of rec.classes
    windows: dict[str, dict]  # mode -> window rule


def check_window_rule(pair: ModelPair, entry: store.Entry) -> None:
    """The benchmark's windows must be cut as the projection's fit data was: same length, same stride."""
    fitted = pair.window_rule(entry.unit)
    have = store.window_rule(entry)
    if fitted is None or None in fitted or have.get("length_s") is None:
        return  # the rule is not recorded on one side (older folders, or whole files)
    if not np.allclose(fitted, (have["length_s"], have["hop_s"])):
        raise ValueError(f"{entry.label()}: windows of {have['length_s']} s with stride {have['hop_s']} s, but the "
                         f"projection was fitted on {fitted[0]} s windows with stride {fitted[1]} s")


def load_data(req: Requirements, benchmark: Benchmark, pair: ModelPair | None = None) -> Data:
    rec = benchmark_recordings(benchmark)
    position = {key: i for i, key in enumerate(rec.keys)}
    audio, recording_of, windows = {}, {}, {}
    for mode, entry in req.audio.items():
        if pair is not None and mode != WHOLE:
            check_window_rule(pair, entry)
        # a benchmark that lists its recordings reads only their rows; otherwise every row must be a known recording
        keep = (lambda rows: rows["key"].astype(str).isin(position).to_numpy()) if rec.listed else None
        x, rows = store.open_rows(entry, keep)
        keys = rows["key"].astype(str).to_numpy()
        unknown = sorted(set(keys) - set(position))
        if unknown:
            raise ValueError(f"{entry.label()}: {len(unknown)} recordings are not in the 'whole' table, e.g. {unknown[:3]}")
        audio[mode] = x
        recording_of[mode] = np.array([position[k] for k in keys], dtype=np.int64)
        windows[mode] = store.window_rule(entry)
    x_text, text_rows = store.load(req.text)
    row_of = {str(t): i for i, t in enumerate(text_rows["text"])}
    return Data(rec, audio, recording_of, x_text[[row_of[c] for c in rec.classes]], windows)


def add_group_sums(sums: np.ndarray, values: np.ndarray, group: np.ndarray) -> None:
    """``sums[g] += sum of the rows of values whose group is g``."""
    order = np.argsort(group, kind="stable")
    groups, starts = np.unique(group[order], return_index=True)
    sums[groups] += np.add.reduceat(values[order], starts, axis=0)


def score_seed(projection: Projection, data: Data, benchmark: Benchmark, n_control: int,
               rng: np.random.Generator) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Metrics per mode and one frame per mode with a line per recording."""
    rec = data.rec
    n, n_classes = len(rec.keys), len(rec.classes)
    text = projection.project_text(data.text)  # [C, d_B]
    score_map = projection.weight @ text.T  # [d_A', C]
    fit_keys = projection.fit_keys()
    in_fit = np.fromiter(((benchmark.dataset, key) in fit_keys for key in rec.keys), bool, n)
    names = np.array(rec.classes, dtype=object)
    results, frames = {}, {}
    for mode, source in data.audio.items():
        # per recording: the mean of its rows before the weight, accumulated chunk by chunk
        group = data.recording_of[mode]
        n_windows = np.bincount(group, minlength=n)
        sums = np.zeros((n, projection.weight.shape[0]), dtype=np.float32)
        window_y = rec.y[group]
        window_hits = window_total = 0
        for start, x in source.chunks():
            rows = projection.before_weight(x)
            add_group_sums(sums, rows, group[start:start + len(rows)])
            if mode != WHOLE:  # also: single windows, before averaging
                y_chunk = window_y[start:start + len(rows)]
                keep = y_chunk >= 0
                if keep.any():
                    window_hits += int((metrics.ranks(rows[keep] @ score_map, y_chunk[keep]) <= 1).sum())
                    window_total += int(keep.sum())
        feature = sums / np.maximum(n_windows, 1)[:, None]
        scored = (rec.y >= 0) & (n_windows > 0)
        if not scored.any():
            raise ValueError(f"benchmark {benchmark.name}, mode {mode}: no recording to score")
        y = rec.y[scored]
        scores = feature @ score_map
        observed = metrics.accuracy(scores[scored], y)
        control = [metrics.accuracy(feature[scored] @ s, y)
                   for s in metrics.random_score_maps(projection.weight.shape[0], text, n_control, rng)]
        block = {
            **observed,
            "chance_top1": 1.0 / n_classes, "chance_top5": min(TOP_K, n_classes) / n_classes,
            "n_recordings": n, "n_scored": int(scored.sum()), "n_unlabelled": rec.n_unlabelled,
            "n_other_label": rec.n_other_label, "n_without_audio": int((n_windows == 0).sum()),
            "n_classes": n_classes, "in_fit_share": float(in_fit[scored].mean()),
            "per_class": metrics.per_class_recall(scores[scored], y, rec.classes),
        }
        if control:
            top1 = np.array([c["top1"] for c in control])
            block["control"] = {"n": n_control, "top1_mean": float(top1.mean()), "top1_std": float(top1.std()),
                                "top5_mean": float(np.mean([c["top5"] for c in control])),
                                "p_top1": metrics.p_value(observed["top1"], top1)}
        if mode != WHOLE:
            block.update({"window": data.windows[mode], "n_windows": len(source),
                          "windows_per_recording": float(n_windows[scored].mean()),
                          "window_top1": window_hits / window_total if window_total else None})
        results[mode] = block

        k = min(TOP_K, n_classes)
        order = np.argsort(-scores, axis=1)[:, :k]
        frame = pd.DataFrame({"key": rec.keys, "label": rec.labels, "scored": scored, "n_windows": n_windows,
                              "in_fit": in_fit})
        for j in range(k):
            frame[f"class_{j + 1}"] = names[order[:, j]]
            frame[f"score_{j + 1}"] = np.take_along_axis(scores, order[:, j:j + 1], axis=1)[:, 0]
        frame["correct"] = scored & (order[:, 0] == rec.y)
        frames[mode] = frame
    return results, frames
