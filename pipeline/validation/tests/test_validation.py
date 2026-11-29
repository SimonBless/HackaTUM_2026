"""Validation stage: the map formula, the metrics, the two modes, checks and claims, on a fake store."""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

STAGE_DIR = Path(__file__).resolve().parents[1]
for path in (STAGE_DIR, STAGE_DIR / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import build_benchmarks  # noqa: E402
import embed_classes  # noqa: E402
import validate  # noqa: E402
from validation_pipeline import cells, metrics, output, scoring, store  # noqa: E402
from validation_pipeline.benchmark import load_benchmark  # noqa: E402
from validation_pipeline.projection import Projection, model_pair  # noqa: E402

_BASE = Path(os.environ.get("HK_TEST_TMP", STAGE_DIR.parents[1] / ".pytest_tmp")) / "validation"  # /tmp is nearly full
D_A, D_B, N_CLASSES = 8, 16, 6
CLASSES = [f"call {c}" for c in range(N_CLASSES)]


@pytest.fixture
def tmp_path(request):
    d = _BASE / f"{request.node.name[:100]}-{os.getpid()}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fake store with one labelled dataset in two windows, the class names, and a planted map."""
    rng = np.random.default_rng(0)
    monkeypatch.setenv("HK_WORK", str(tmp_path / "store"))
    monkeypatch.setenv("HK_ALIGNMENTS", str(tmp_path / "alignments"))
    monkeypatch.setenv("HK_VALIDATION", str(tmp_path / "validation"))
    monkeypatch.setenv("HK_VALIDATION_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("HK_AGENT", "tester")
    n = 240
    weight = metrics_random_map(D_A, D_B, rng)
    directions = np.linalg.qr(rng.standard_normal((D_A, D_A)))[0][:N_CLASSES]
    y = rng.integers(0, N_CLASSES, n)
    keys = [f"clip{i:03d}" for i in range(n)]
    labels = [CLASSES[c] for c in y]
    labels[0] = None
    store_dir = tmp_path / "store"

    def write(modality, dataset, unit, model, x, table, window=None):
        entry = store.Entry(modality, dataset, unit, model, 1)
        unit_dir = entry.unit_dir
        entry.model_dir.mkdir(parents=True, exist_ok=True)
        np.save(entry.layer_path, x.astype(np.float16))
        (entry.model_dir / "meta.json").write_text(json.dumps({"created": "t0", "layers": [1]}))
        table.to_parquet(entry.row_table_path, index=False)
        if window:
            (unit_dir / "window.json").write_text(json.dumps(window))

    write("audio", "zf", "whole", "enc", directions[y] + 0.05 * rng.standard_normal((n, D_A)),
          pd.DataFrame({"row": np.arange(n), "key": keys, "behavior_label": labels}))
    window_keys = np.repeat(keys, 4)  # four noisy windows per recording
    write("audio", "zf", "1s", "enc", directions[np.repeat(y, 4)] + 0.9 * rng.standard_normal((4 * n, D_A)),
          pd.DataFrame({"row": np.arange(4 * n), "key": window_keys, "behavior_label": np.repeat(labels, 4)}),
          window={"length_s": 1.0, "hop_s": 1.0, "rule": "non-overlapping"})
    write("text", "zf_calls", "classes", "txt", directions @ weight,
          pd.DataFrame({"row": np.arange(N_CLASSES), "text": CLASSES}))
    benchmark = tmp_path / "zf_calls.yaml"
    benchmark.write_text("dataset: zf\nlabel: behavior_label\n")

    def projection(name, unit, seeds=(1, 2, 3), shared=None):
        side_a = {"modality": "audio", "model": "enc", "layer": 1, "sources": [{"dataset": "zf", "unit": unit}]}
        side_b = {"modality": "text", "model": "txt", "layer": 1, "sources": [{"dataset": "zf", "unit": "labels"}]}
        for seed in seeds:
            folder = tmp_path / "alignments" / name / f"seed_{seed}"
            folder.mkdir(parents=True)
            np.savez(folder / "transform.npz", weight=weight, mean_a=np.zeros(D_A, np.float32),
                     mean_b=np.zeros(D_B, np.float32))
            (folder / "alignment.json").write_text(json.dumps(
                {"a": side_a, "b": side_b, "fingerprint": {"seed": seed}, "warnings": []}))
            pd.DataFrame({"dataset": "zf", "unit": unit, "row": np.arange(n // 2), "key": keys[:n // 2]}
                         ).to_parquet(folder / "rows_a.parquet", index=False)
        if shared is not None:
            (tmp_path / "alignments" / name / "projection.json").write_text(json.dumps(shared(side_a, side_b)))
        return name

    return type("World", (), {"path": tmp_path, "benchmark": str(benchmark), "projection": staticmethod(projection),
                              "n": n, "store": store_dir, "classes_dir": store.classes_root() / "zf_calls",
                              "directions": directions, "weight": weight})


def metrics_random_map(rows, cols, rng):
    q, r = np.linalg.qr(rng.standard_normal((cols, rows)))
    return (q * np.sign(np.diag(r))).T.astype(np.float32)


def run(world, name, *extra):
    return validate.main(["--projection", name, "--benchmark", world.benchmark, "--n-control", "20", *extra])


def test_projection_formula_matches_the_alignment_stage():
    sys.path.insert(0, str(STAGE_DIR.parent / "alignment"))
    transform = pytest.importorskip("alignment_pipeline.transform")
    rng = np.random.default_rng(1)
    for with_pca in (False, True):
        weight = metrics_random_map(6, 10, rng)
        pca = (rng.standard_normal(9) * 0.1, np.linalg.qr(rng.standard_normal((9, 6)))[0].T) if with_pca else (None, None)
        mean_a, mean_b = rng.standard_normal(6) * 0.1, rng.standard_normal(10) * 0.1
        ours = Projection(weight, mean_a.astype(np.float32), mean_b.astype(np.float32),
                          *(None if p is None else p.astype(np.float32) for p in pca))
        theirs = transform.Alignment(weight, mean_a, mean_b, *pca)
        x, t = rng.standard_normal((20, 9 if with_pca else 6)), rng.standard_normal((5, 10))
        assert np.allclose(ours.project_audio(x), theirs.transform_a(x), atol=1e-5)
        assert np.allclose(ours.project_text(t), theirs.transform_b(t), atol=1e-6)


def test_accuracy_on_a_hand_example():
    scores = np.zeros((4, 7))
    scores[0, 0] = 1.0                      # true 0 is best: rank 1
    scores[1, [2, 3, 4, 5]] = [4, 3, 2, 1]  # true 5 is fourth: in the top 5, not top 1
    scores[2, :6] = [6, 5, 4, 3, 2, 1]      # true 6 is last: rank 7
    scores[3, :] = 0.5                      # all tied: the true class shares rank 4
    y = np.array([0, 5, 6, 2])
    assert metrics.ranks(scores, y).tolist() == [1.0, 4.0, 7.0, 4.0]
    assert metrics.accuracy(scores, y) == {"top1": 0.25, "top5": 0.75}


def test_fast_random_maps_are_distributed_like_full_random_maps():
    rng = np.random.default_rng(2)
    d_a, d_b, n = 3, 6, 4000
    text = rng.standard_normal((2, d_b)).astype(np.float32)
    fast = np.stack(list(metrics.random_score_maps(d_a, text, n, rng)))
    full = np.stack([metrics_random_map(d_a, d_b, rng) @ text.T for _ in range(n)])
    assert fast.shape == full.shape == (n, d_a, 2)
    for statistic in (lambda s: (s ** 2).sum(axis=(1, 2)), lambda s: np.abs(s).max(axis=(1, 2)),
                      lambda s: s[:, 0, 0] * s[:, 0, 1]):
        a, b = statistic(fast), statistic(full)
        assert abs(a.mean() - b.mean()) < 5 * np.sqrt(a.var() / n + b.var() / n) + 1e-3
        assert abs(a.std() - b.std()) < 0.1 * b.std() + 1e-3


def test_a_projection_fitted_on_whole_files_is_scored_in_one_mode(world):
    name = world.projection("p_whole", "whole")
    assert run(world, name) == 0
    cell = output.cell_dir(name, "zf_calls")
    result = json.loads((cell / "seed_1" / "metrics.json").read_text())
    assert list(result["modes"]) == ["whole"]
    m = result["modes"]["whole"]
    assert m["top1"] > 0.95 and m["top5"] == 1.0
    assert m["chance_top1"] == pytest.approx(1 / N_CLASSES) and m["chance_top5"] == pytest.approx(5 / N_CLASSES)
    assert m["n_recordings"] == world.n and m["n_scored"] == world.n - 1 and m["n_unlabelled"] == 1
    assert m["control"]["top1_mean"] < 0.5 and m["control"]["p_top1"] == pytest.approx(1 / 21)
    assert 0.45 < m["in_fit_share"] < 0.55
    assert result["classes"] == CLASSES
    frame = pd.read_parquet(cell / "seed_1" / "per_recording_whole.parquet")
    assert len(frame) == world.n and not frame["scored"].iloc[0] and frame["correct"].sum() == round(m["top1"] * m["n_scored"])
    summary = json.loads((cell / "summary.json").read_text())
    assert summary["seeds"] == [1, 2, 3] and summary["modes"]["whole"]["top1"]["std"] == 0.0
    assert not (cell / "claim.json").exists()  # released at the end
    assert len(list((world.path / "runs").glob("*__zf_calls/run.json"))) == 1

    stamp = (cell / "seed_1" / "metrics.json").stat().st_mtime_ns
    assert run(world, name) == 0  # nothing changed: every seed is skipped
    assert (cell / "seed_1" / "metrics.json").stat().st_mtime_ns == stamp
    assert cells.cell_status(name, load_benchmark(world.benchmark))["state"] == cells.DONE


def test_a_projection_fitted_on_windows_is_scored_on_whole_files_and_on_averaged_windows(world):
    name = world.projection("p_windows", "1s", seeds=(1,))
    assert model_pair(name).fit_windows == ("1s",)
    assert run(world, name) == 0
    modes = json.loads((output.cell_dir(name, "zf_calls") / "seed_1" / "metrics.json").read_text())["modes"]
    assert list(modes) == ["whole", "windows_1s"]
    windows = modes["windows_1s"]
    assert windows["n_scored"] == modes["whole"]["n_scored"]  # the same recordings in both modes
    assert windows["n_windows"] == 4 * world.n and windows["windows_per_recording"] == 4.0
    assert windows["window"]["hop_s"] == 1.0
    assert windows["top1"] > windows["window_top1"] + 0.1  # averaging the projected windows helps
    assert modes["whole"]["top1"] > 0.95


def test_averaging_projected_windows_is_what_the_windows_mode_computes(world):
    name = world.projection("p_avg", "1s", seeds=(1,))
    benchmark = load_benchmark(world.benchmark)
    pair = model_pair(name)
    data = scoring.load_data(scoring.requirements(pair, benchmark), benchmark, pair)
    projection = Projection.load(name, 1)
    _, frames = scoring.score_seed(projection, data, benchmark, 0, np.random.default_rng(0))
    z = projection.project_audio(data.audio["windows_1s"].read())  # project every window ...
    t = projection.project_text(data.text)
    frame = frames["windows_1s"]
    for r in (1, 17, 100):
        mean = z[data.recording_of["windows_1s"] == r].mean(axis=0)  # ... average them, match the average to the texts
        assert frame["class_1"].iloc[r] == CLASSES[int(np.argmax(mean @ t.T))]
        assert frame["score_1"].iloc[r] == pytest.approx(float(np.max(mean @ t.T)), abs=1e-5)


def test_check_reports_what_is_missing_and_scoring_waits(world, capsys):
    name = world.projection("p_check", "1s", seeds=(1,))
    text_dir = world.classes_dir
    shutil.move(text_dir / "txt", text_dir / "txt.away")
    assert run(world, name, "--check") == validate.NOT_READY
    out = capsys.readouterr().out
    assert "missing      classes/zf_calls/txt L01" in out and "ready        audio/zf/1s/enc L01" in out
    assert "embed_classes.py --projection p_check --benchmark zf_calls" in out
    assert not (world.path / "validation" / "p_check").exists()  # --check writes nothing
    status = cells.cell_status(name, load_benchmark(world.benchmark))
    assert status["state"] == cells.TODO and status["missing"] == ["classes/zf_calls/txt L01"]

    (text_dir / ".txt.tmp-123").mkdir()  # the text stage is writing it
    assert cells.cell_status(name, load_benchmark(world.benchmark))["state"] == cells.EMBEDDING
    assert run(world, name) == validate.NOT_READY  # not scored, the claim stays with this agent
    assert output.read_claim(output.cell_dir(name, "zf_calls"))["agent"] == "tester"

    shutil.move(text_dir / "txt.away", text_dir / "txt")
    assert run(world, name) == 0

    assert validate.main(["--benchmark", world.benchmark, "--print-classes"]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-N_CLASSES:] == [f"- {c}" for c in CLASSES]


def test_stored_class_names_must_cover_the_benchmark(world):
    name = world.projection("p_stale", "whole", seeds=(1,))
    table = world.classes_dir / "txt" / "texts.parquet"
    texts = pd.read_parquet(table)
    texts.loc[2, "text"] = "another name"
    texts.to_parquet(table, index=False)
    checks = {c.entry.modality: c for c in scoring.check(
        scoring.requirements(model_pair(name), load_benchmark(world.benchmark)),
        load_benchmark(world.benchmark), CLASSES)}
    assert checks["text"].state == store.MISSING and "call 2" in checks["text"].note


def test_a_cell_is_held_by_one_agent(world, monkeypatch):
    name = world.projection("p_claim", "whole", seeds=(1,))
    cell = output.cell_dir(name, "zf_calls")
    assert run(world, name, "--claim", "--agent", "agent-a") == 0
    assert run(world, name, "--agent", "agent-b") == validate.CLAIMED
    assert not (cell / "summary.json").exists()
    assert cells.cell_status(name, load_benchmark(world.benchmark))["state"] == cells.CLAIMED
    assert output.release(cell, "agent-b") is False

    old = (cell / "claim.json").stat().st_mtime - 3600 * (output.CLAIM_HOURS + 1)
    os.utime(cell / "claim.json", (old, old))  # a claim nobody refreshed is stale and can be taken
    assert run(world, name, "--agent", "agent-b") == 0
    assert (cell / "summary.json").exists()


def test_classes_can_be_restricted_and_must_exist(world):
    path = world.path / "zf_three.yaml"
    path.write_text("dataset: zf\nlabel: behavior_label\nclasses: [call 0, call 1, call 2]\n")
    rec = scoring.benchmark_recordings(load_benchmark(path))
    assert rec.classes == ["call 0", "call 1", "call 2"] and rec.n_unlabelled == 1
    assert rec.n_other_label == int((rec.y < 0).sum()) - 1 > 0
    path.write_text("dataset: zf\nlabel: behavior_label\nclasses: [call 0, purr]\n")
    with pytest.raises(ValueError, match="purr"):
        scoring.benchmark_recordings(load_benchmark(path))
    path.write_text("dataset: zf\nlabel: behavior_label\ntexts: labels\n")
    with pytest.raises(ValueError, match="unknown fields"):
        load_benchmark(path)


def test_projection_json_gives_the_window_rule_and_a_different_stride_is_refused(world):
    def shared(stride):
        def build(side_a, side_b):
            source = {**side_a["sources"][0], "window": {"length_s": 1.0, "hop_s": stride}}
            return {"schema_version": 1, "a": {**side_a, "sources": [source]}, "b": side_b}
        return build

    same = world.projection("p_same_stride", "1s", seeds=(1,), shared=shared(1.0))
    assert model_pair(same).window_rule("1s") == (1.0, 1.0)
    assert run(world, same) == 0
    other = world.projection("p_other_stride", "1s", seeds=(1,), shared=shared(0.5))
    with pytest.raises(ValueError, match="stride"):
        run(world, other)


def test_an_audio_to_audio_projection_is_refused(world):
    name = world.projection("p_audio_audio", "whole", seeds=(1,))
    info_path = world.path / "alignments" / name / "seed_1" / "alignment.json"
    info = json.loads(info_path.read_text())
    info["b"]["modality"] = "audio"
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="audio \\(A\\) into text \\(B\\)"):
        model_pair(name)
    assert cells.cell_status(name, load_benchmark(world.benchmark))["state"] == cells.UNSUPPORTED


class FakeEncoder:
    """Stands in for the text model. It records every text it is asked to embed."""

    def __init__(self, table: dict):
        self.table, self.asked = table, []

    def embed_mean(self, texts, batch_size=8):
        self.asked.extend(texts)
        rows = np.stack([self.table[t] for t in texts]).astype(np.float32)
        return np.stack([np.zeros_like(rows), rows])  # layer 0, layer 1


def test_only_the_benchmark_class_names_are_embedded(world, monkeypatch, capsys):
    """The projection folder says which text model to use; nothing of the training side's texts is read."""
    def shared(side_a, side_b):
        training_text = {"dataset": "zf", "unit": "labels",  # paths that do not exist: opening them would fail
                         "layer_file": "/nonexistent/training/text/layer_01.npy",
                         "row_table": "/nonexistent/training/text/texts.parquet",
                         "embedding": {"encoder": "fake", "pooling": "mean over the tokens", "n_texts": 99,
                                       "list": "labels", "batch_size": 64}}
        return {"schema_version": 1, "a": side_a, "b": {**side_b, "sources": [training_text]}}

    name = world.projection("p_embed", "whole", seeds=(1,), shared=shared)
    shutil.rmtree(world.classes_dir)
    encoder = FakeEncoder({c: world.directions[i] @ world.weight for i, c in enumerate(CLASSES)})
    seen = {}
    monkeypatch.setattr(embed_classes, "load_encoder", lambda spec, device: seen.update(spec) or encoder)
    args = ["--projection", name, "--benchmark", world.benchmark, "--device", "cpu"]

    assert embed_classes.main(args) == 0
    assert encoder.asked == CLASSES  # exactly the class names, unchanged, and nothing else
    assert seen == {"encoder": "fake", "pooling": "mean over the tokens"}  # the model, not the training text list
    entry = store.Entry("text", "zf_calls", "classes", "txt", 1)
    assert store.state(entry) == store.READY
    assert pd.read_parquet(entry.row_table_path)["text"].tolist() == CLASSES
    meta = json.loads((entry.model_dir / "meta.json").read_text())
    assert meta["layers"] == [0, 1] and meta["encoder"] == "fake" and "checks" not in meta and "list" not in meta
    assert embed_classes.main(args) == 0 and "already there" in capsys.readouterr().out
    assert encoder.asked == CLASSES  # the second call embedded nothing
    assert run(world, name) == 0  # and the cell can now be scored
    result = json.loads((output.cell_dir(name, "zf_calls") / "seed_1" / "metrics.json").read_text())
    assert result["modes"]["whole"]["top1"] > 0.95


def test_no_validation_code_reads_the_training_text_store():
    """Guard: the training-side text lists live in <HK_WORK>/text; no validation module may build that path."""
    # the one exception (AGENTS.md V2): translation reads the fit vocabulary as the words to translate into
    allowed = {"translation.py": {'"text" /'}}
    for path in list((STAGE_DIR / "validation_pipeline").glob("*.py")) + list((STAGE_DIR / "scripts").glob("*.py")):
        source = path.read_text()
        for forbidden in ('"text" /', "/ 'text'", "embeddings/text", "rows_b", "layer_file", "row_table\"]",
                          "bag_of_words"):
            if forbidden not in allowed.get(path.name, ()):
                assert forbidden not in source, f"{path.name} mentions {forbidden!r}"


def test_a_benchmark_can_list_its_recordings(world):
    """Only the listed recordings are read and scored, in both modes; their labels come from the list."""
    name = world.projection("p_listed", "1s", seeds=(1,))
    whole = pd.read_parquet(world.store / "audio" / "zf" / "whole" / "windows.parquet")
    labelled = whole[whole["behavior_label"].notna()]
    listed = labelled[labelled["behavior_label"].isin(CLASSES[:3])].iloc[:40][["key", "behavior_label"]]
    listed.rename(columns={"behavior_label": "label"}).to_csv(world.path / "zf_listed.csv", index=False)
    bench = world.path / "zf_listed.yaml"
    bench.write_text("dataset: zf\nrecordings: zf_listed.csv\n")
    benchmark = load_benchmark(bench)
    assert benchmark.label is None and benchmark.labelled_by == "list zf_listed.csv"
    rec = scoring.benchmark_recordings(benchmark)
    assert rec.listed and len(rec.keys) == 40 and rec.classes == CLASSES[:3] and rec.n_unlabelled == 0

    table = {c: world.directions[i] @ world.weight for i, c in enumerate(CLASSES)}
    encoder = FakeEncoder(table)
    import pytest as _pytest
    monkey = _pytest.MonkeyPatch()
    monkey.setattr(embed_classes, "load_encoder", lambda spec, device: encoder)
    (world.path / "alignments" / name / "projection.json").write_text(json.dumps({
        "a": {"modality": "audio", "model": "enc", "layer": 1, "sources": [{"dataset": "zf", "unit": "1s"}]},
        "b": {"modality": "text", "model": "txt", "layer": 1,
              "sources": [{"embedding": {"encoder": "fake", "pooling": "mean over the tokens"}}]}}))
    try:
        assert embed_classes.main(["--projection", name, "--benchmark", str(bench), "--device", "cpu"]) == 0
    finally:
        monkey.undo()
    assert encoder.asked == CLASSES[:3]  # the three class names of this benchmark, nothing else

    assert validate.main(["--projection", name, "--benchmark", str(bench), "--n-control", "5"]) == 0
    modes = json.loads((output.cell_dir(name, "zf_listed") / "seed_1" / "metrics.json").read_text())["modes"]
    for mode in ("whole", "windows_1s"):
        assert modes[mode]["n_recordings"] == modes[mode]["n_scored"] == 40 and modes[mode]["n_classes"] == 3
    assert modes["windows_1s"]["n_windows"] == 160  # four windows of each listed recording, no others
    assert modes["whole"]["top1"] > 0.95

    before = benchmark.sha256
    with open(world.path / "zf_listed.csv", "a") as f:
        f.write("clip999,call 0\n")  # a recording the dataset does not have
    assert load_benchmark(bench).sha256 != before  # the list is part of the benchmark's identity
    with pytest.raises(ValueError, match="not in dataset"):
        scoring.benchmark_recordings(load_benchmark(bench))
    bench.write_text("dataset: zf\nlabel: behavior_label\nrecordings: zf_listed.csv\n")
    with pytest.raises(ValueError, match="either 'label' or 'recordings'"):
        load_benchmark(bench)


def test_the_cap_per_class_is_deterministic_and_keeps_small_classes_whole():
    frame = pd.DataFrame({"key": [f"k{i:04d}" for i in range(1000)], "label": ["big"] * 900 + ["small"] * 100})
    first = build_benchmarks.cap_per_class(frame.sample(frac=1, random_state=1), 300)
    second = build_benchmarks.cap_per_class(frame, 300)
    assert first.equals(second)  # the order of the input does not matter
    assert first["label"].value_counts().to_dict() == {"big": 300, "small": 100}
    assert first["key"].is_unique and list(first.columns) == ["key", "label"]
    smaller = build_benchmarks.cap_per_class(frame, 100)  # balanced at the smallest class: a subset of the above
    assert smaller["label"].value_counts().to_dict() == {"big": 100, "small": 100}
    assert set(smaller["key"]) <= set(first["key"])


# ------------------------------------------------------------------ fixes from the code review
def test_a_claim_appears_complete_and_a_young_unreadable_one_is_not_taken(world):
    cell = world.path / "validation" / "p" / "b"
    assert output.claim(cell, "agent-a") is None
    assert json.loads((cell / "claim.json").read_text())["agent"] == "agent-a"  # written whole, never empty
    assert output.claim(cell, "agent-b")["agent"] == "agent-a"
    assert output.claim(cell, "agent-a") is None  # an agent can take its own claim again
    assert not list(cell.glob(".claim.*"))  # no temp files left behind

    (cell / "claim.json").write_text("")  # as if another agent were in the middle of writing
    assert output.claim(cell, "agent-b") == {"agent": "unknown"}  # young and unreadable: hands off
    assert (cell / "claim.json").exists() and not output.release(cell, "agent-b")
    old = (cell / "claim.json").stat().st_mtime - 3600 * (output.CLAIM_HOURS + 1)
    os.utime(cell / "claim.json", (old, old))
    assert output.claim(cell, "agent-b") is None  # only a stale claim may be taken over


def test_agents_without_a_name_do_not_share_an_identity(world, monkeypatch):
    monkeypatch.delenv("HK_AGENT")
    assert output.agent_id().endswith(f":{os.getpid()}") and output.agent_id("x") == "x"
    name = world.projection("p_noname", "whole", seeds=(1,))
    with pytest.raises(SystemExit):  # holding a cell across commands needs a name
        run(world, name, "--claim")
    assert run(world, name) == 0  # plain scoring works and leaves no claim
    assert not (output.cell_dir(name, "zf_calls") / "claim.json").exists()


def test_a_failed_run_gives_the_cell_back(world, monkeypatch):
    name = world.projection("p_fail", "whole", seeds=(1,))
    monkeypatch.setattr(scoring, "score_seed", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        run(world, name)
    cell = output.cell_dir(name, "zf_calls")
    assert not (cell / "claim.json").exists()
    assert cells.cell_status(name, load_benchmark(world.benchmark))["state"] == cells.READY


def test_results_from_changed_inputs_are_not_done_and_not_averaged_in(world):
    name = world.projection("p_stale_inputs", "whole")
    benchmark = world.path / "zf_three.yaml"
    benchmark.write_text("dataset: zf\nlabel: behavior_label\n")
    shutil.copytree(world.classes_dir, world.classes_dir.with_name("zf_three"))
    args = ["--projection", name, "--benchmark", str(benchmark), "--n-control", "5"]
    assert validate.main(args) == 0
    cell = output.cell_dir(name, "zf_three")
    assert cells.cell_status(name, load_benchmark(benchmark))["state"] == cells.DONE
    stored = output.read_seed(cell, 1)["fingerprint"]  # the map's identity only, nothing about what it was fitted on
    assert set(stored["projection"]) == {"created", "transform_bytes", "transform_mtime_ns"}

    benchmark.write_text("dataset: zf\nlabel: behavior_label\nclasses: [call 0, call 1, call 2]\n")  # edited
    assert cells.cell_status(name, load_benchmark(benchmark))["state"] == cells.READY  # no longer done
    assert validate.main([*args, "--seed", "2"]) == 0  # only one seed is scored again
    summary = output.read_summary(cell)
    assert summary["seeds"] == [2] and summary["modes"]["whole"]["n_classes"] == 3  # the old seeds are left out
    assert cells.cell_status(name, load_benchmark(benchmark))["state"] == cells.READY  # two seeds still to do
    assert validate.main(args) == 0
    assert output.read_summary(cell)["seeds"] == [1, 2, 3]
    assert cells.cell_status(name, load_benchmark(benchmark))["state"] == cells.DONE

    assert validate.main([*args[:-1], "0", "--seed", "3"]) == 0  # one seed without the control: no crash
    summary = output.read_summary(cell)
    assert summary["seeds"] == [1, 2, 3] and len(summary["modes"]["whole"]["p_top1_per_seed"]) == 2
    with pytest.raises(SystemExit, match="not a finished seed"):
        validate.main([*args, "--seed", "99"])
    assert not (cell / "claim.json").exists()


def test_seed_folders_of_another_fit_are_not_scored(world, capsys):
    from validation_pipeline.projection import finished_seeds, foreign_seeds
    name = world.projection("p_foreign", "whole", shared=lambda a, b: {"a": a, "b": b, "fingerprint": {"fit": "new"}})
    for seed, fit in ((1, "new"), (2, "new"), (3, "old")):
        path = world.path / "alignments" / name / f"seed_{seed}" / "alignment.json"
        info = json.loads(path.read_text())
        info["fingerprint"] = {"seed": seed, "fit": fit}
        path.write_text(json.dumps(info))
    assert finished_seeds(name) == [1, 2] and foreign_seeds(name) == [3]
    assert run(world, name) == 0
    assert "seed folders [3] were fitted from other inputs" in capsys.readouterr().out
    assert output.read_summary(output.cell_dir(name, "zf_calls"))["seeds"] == [1, 2]


def test_a_temp_folder_left_by_a_killed_job_does_not_block_forever(world, monkeypatch):
    entry = store.Entry("text", "zf_calls", "classes", "txt", 1)
    shutil.rmtree(entry.model_dir)
    left = entry.unit_dir / ".txt.tmp-4242"
    left.mkdir()
    assert store.state(entry) == store.IN_PROGRESS
    old = left.stat().st_mtime - 3600 * (store.STALE_HOURS + 1)
    os.utime(left, (old, old))
    assert store.state(entry) == store.MISSING

    name = world.projection("p_killed", "whole", seeds=(1,), shared=lambda a, b: {
        "a": a, "b": {**b, "sources": [{"embedding": {"encoder": "fake", "pooling": "mean over the tokens"}}]}})

    class Broken:
        def embed_mean(self, texts, batch_size=8):
            return np.zeros((2, len(texts), D_B), dtype=np.float32)

    monkeypatch.setattr(embed_classes, "load_encoder", lambda spec, device: Broken())
    monkeypatch.setattr(embed_classes, "write_entry", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        embed_classes.main(["--projection", name, "--benchmark", world.benchmark, "--device", "cpu"])
    assert [p.name for p in entry.unit_dir.iterdir()] == [".txt.tmp-4242"]  # its own temp folder is gone


def test_rows_are_read_in_chunks_with_the_same_result(world, monkeypatch):
    name = world.projection("p_chunks", "1s", seeds=(1,))
    assert run(world, name) == 0
    cell = output.cell_dir(name, "zf_calls")
    whole_file = output.read_seed(cell, 1)["modes"]
    monkeypatch.setattr(store, "CHUNK_ROWS", 7)  # many small chunks, cutting through recordings
    monkeypatch.setattr(store.Rows.chunks, "__defaults__", (7,))
    assert run(world, name, "--overwrite") == 0
    chunked = output.read_seed(cell, 1)["modes"]
    for mode in ("whole", "windows_1s"):
        for key in ("top1", "top5", "n_scored"):
            assert chunked[mode][key] == whole_file[mode][key]
    assert chunked["windows_1s"]["window_top1"] == whole_file["windows_1s"]["window_top1"]


def test_embedding_class_names_leaves_a_run_record(world, monkeypatch):
    name = world.projection("p_record", "whole", seeds=(1,), shared=lambda a, b: {
        "a": a, "b": {**b, "sources": [{"embedding": {"encoder": "fake", "pooling": "mean over the tokens"}}]}})
    shutil.rmtree(world.classes_dir)
    encoder = FakeEncoder({c: world.directions[i] @ world.weight for i, c in enumerate(CLASSES)})
    monkeypatch.setattr(embed_classes, "load_encoder", lambda spec, device: encoder)
    assert embed_classes.main(["--projection", name, "--benchmark", world.benchmark, "--device", "cpu"]) == 0
    records = list((world.path / "runs").glob("*_embed-classes_txt/run.jsonl"))
    assert len(records) == 1 and json.loads(records[0].read_text())["benchmarks"] == ["zf_calls"]
