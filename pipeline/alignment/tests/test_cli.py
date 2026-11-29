"""scripts/align.py and align.sbatch end to end on a fake store: files, rows, reruns, mismatches, failures, signals,
Slurm (PRD 5, 7, 9)."""

import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from align_helpers import FAST, clustered, random_rotation
from alignment_pipeline import UPSTREAM_COMMIT
from alignment_pipeline import output as output_module
from alignment_pipeline.output import read_seed_status, recover_stale, write_alignment
from alignment_pipeline.transform import Alignment

STAGE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("align_script", STAGE / "scripts" / "align.py")
align_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(align_script)
DATE = "2026-11-28"


@pytest.fixture
def setup(roots, make_source, tmp_path):
    """Two audio and two text sources with a planted relation, and a config over all four."""
    x = clustered(900, 8, 0)
    y = x @ random_rotation(8, 12, 1)
    make_source("audio", "zf", "whole", "am", {1: x[:300], 2: x[:300]}, default_layer=2)
    make_source("audio", "mk", "whole", "am", {1: x[300:450], 2: x[300:450]}, default_layer=2)
    make_source("text", "zf", "labels", "tm", {5: y[450:750]})
    make_source("text", "mk", "labels", "tm", {5: y[750:]})
    config = {
        "a": {"modality": "audio", "model": "am", "layer": "default",
              "sources": [{"dataset": "zf", "unit": "whole"}, {"dataset": "mk", "unit": "whole"}]},
        "b": {"modality": "text", "model": "tm",
              "sources": [{"dataset": "zf", "unit": "labels"}, {"dataset": "mk", "unit": "labels"}]},
        "params": FAST,
        "seeds": [1, 2],
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path, config


def run(config_path, roots, *extra):
    return align_script.main([str(config_path), "--runs-dir", str(roots.runs), "--run-date", DATE, *extra])


def only_alignment(roots):
    (name,) = [p.name for p in roots.alignments.iterdir()]
    return roots.alignments / name


def record_dir(roots):
    (record,) = list(roots.runs.iterdir())
    return record


def events(roots, seed):
    return read_seed_status(record_dir(roots), seed)


def test_fits_every_seed_and_writes_four_files(setup, roots):
    path, _ = setup
    assert run(path, roots) == 0
    adir = only_alignment(roots)
    assert re.fullmatch(r"am\.L02\.mk-whole\+zf-whole__tm\.L05\.mk-labels\+zf-labels__geowarp-[0-9a-f]{8}", adir.name)
    assert sorted(p.name for p in adir.iterdir()) == ["projection.json", "seed_1", "seed_2"]
    for seed in (1, 2):
        d = adir / f"seed_{seed}"
        assert sorted(p.name for p in d.iterdir()) == ["alignment.json", "rows_a.parquet", "rows_b.parquet",
                                                       "transform.npz"]
        info = json.loads((d / "alignment.json").read_text())
        assert info["name"] == adir.name and info["seed"] == seed and info["params"] == FAST
        assert info["upstream"]["commit"] == UPSTREAM_COMMIT and info["cpu"]["torch_threads"] == 4
        assert [s["dataset"] for s in info["a"]["sources"]] == ["mk", "zf"]
        assert info["a"]["layer"] == 2 and info["a"]["layer_requested"] == "default" and info["b"]["layer"] == 5
        assert (info["n_a"], info["n_b"], info["d_a"], info["d_b"]) == (450, 450, 8, 12)
        rows_a = pd.read_parquet(d / "rows_a.parquet")
        assert rows_a["dataset"].tolist() == ["mk"] * 150 + ["zf"] * 300
        assert rows_a["row"].tolist() == list(range(150)) + list(range(300))
        assert rows_a["key"].tolist()[0] == "mk-0" and rows_a["source"].tolist()[-1] == 1
        rows_b = pd.read_parquet(d / "rows_b.parquet")
        assert rows_b["key"].tolist()[0] == "mk text 0" and len(rows_b) == 450
        al = Alignment.load(adir.name, seed=seed)
        assert al.transform_a(np.ones((2, 8))).shape == (2, 12)
    projection = json.loads((adir / "projection.json").read_text())
    assert projection["schema_version"] == 1 and projection["name"] == adir.name and projection["params"] == FAST
    assert projection["store_root"] == str(roots.store) and projection["method"] == "geowarp"
    assert (projection["d_a"], projection["d_b"], projection["d_a_mapped"], projection["projection_applied"]) == \
        (8, 12, 8, False)
    assert (projection["a"]["n_rows"], projection["a"]["dim"], projection["b"]["layer"]) == (450, 8, 5)
    mk, zf = projection["a"]["sources"]
    assert (mk["dataset"], zf["dataset"], mk["key_column"]) == ("mk", "zf", "key")
    assert mk["window"]["hop_s"] == 0.5 and mk["window"]["wds_git_commit"] == "c0ffee1" and "text_list" not in mk
    assert mk["embedding"]["encoder"] == "am-encoder" and mk["embedding"]["pooling"] == "mean over tokens"
    assert not {"layers", "dims", "checks"} & set(mk["embedding"])  # per-layer lists stay in the store
    text = projection["b"]["sources"][0]
    assert text["key_column"] == "text" and text["text_list"]["sources"][0]["sha256"] == "ab" * 32
    assert "window" not in text
    for seed in (1, 2):  # a seed belongs to the projection if its fingerprint without the seed matches
        info = json.loads((adir / f"seed_{seed}" / "alignment.json").read_text())
        assert {k: v for k, v in info["fingerprint"].items() if k != "seed"} == projection["fingerprint"]
    record = record_dir(roots)
    assert record.name == f"{DATE}_{adir.name}"
    assert (record / "config.yaml").read_text() == path.read_text()
    assert json.loads((record / "run.json").read_text())["seeds"] == [1, 2]
    assert [e["status"] for e in events(roots, 1)] == ["running", "done"]
    assert events(roots, 1)[-1]["output"] == str(adir / "seed_1")
    assert not list(adir.glob("*partial*"))



def test_projection_is_backfilled_for_finished_seeds_without_refitting(setup, roots, capsys):
    path, _ = setup
    assert run(path, roots) == 0
    adir = only_alignment(roots)
    written = (adir / "projection.json").read_text()
    (adir / "projection.json").unlink()
    weights = {s: (adir / f"seed_{s}" / "transform.npz").stat().st_mtime_ns for s in (1, 2)}
    assert run(path, roots, "--dry-run") == 0
    assert "projection.json missing" in capsys.readouterr().out
    assert run(path, roots, "--submit") == 0  # nothing to fit, so it says how to write the file
    assert "run without --submit to write it" in capsys.readouterr().out
    assert run(path, roots) == 0
    assert (adir / "projection.json").read_text() == written  # the same bytes as the fit wrote
    assert {s: (adir / f"seed_{s}" / "transform.npz").stat().st_mtime_ns for s in (1, 2)} == weights
    assert [e["status"] for e in events(roots, 1)][-1] == "skipped"
    assert run(path, roots, "--dry-run") == 0
    assert "projection.json current" in capsys.readouterr().out


def test_a_projection_of_other_inputs_blocks_new_seeds(setup, roots, monkeypatch, capsys):
    path, _ = setup
    assert run(path, roots, "--seed", "1") == 0
    adir = only_alignment(roots)
    projection = json.loads((adir / "projection.json").read_text())
    projection["fingerprint"]["a"][0]["n_rows"] = 1  # as if the store entry had other rows
    (adir / "projection.json").write_text(json.dumps(projection))
    assert run(path, roots, "--seed", "2") == 1
    assert "describes other inputs" in events(roots, 2)[-1]["error"] and not (adir / "seed_2").exists()
    assert run(path, roots, "--dry-run") == 0
    assert "projection.json MISMATCH" in capsys.readouterr().out
    calls = []
    with monkeypatch.context() as patch:
        patch.setattr(align_script.subprocess, "run",
                      lambda cmd, **kw: calls.append(cmd) or type("R", (), {"returncode": 0})())
        assert run(path, roots, "--submit") == 1 and calls == []
    assert run(path, roots, "--seed", "2", "--overwrite") == 0
    assert json.loads((adir / "projection.json").read_text())["fingerprint"]["a"][0]["n_rows"] == 150


def test_stale_or_unreadable_projection_is_rewritten(setup, roots):
    path, _ = setup
    assert run(path, roots, "--seed", "1") == 0
    adir = only_alignment(roots)
    written = (adir / "projection.json").read_text()
    (adir / "projection.json").write_text("{not json")
    assert run(path, roots, "--seed", "1") == 0
    assert (adir / "projection.json").read_text() == written


def test_unit_files_are_optional_but_must_be_valid(roots, make_source, tmp_path, capsys):
    x = clustered(60, 4, 0)
    make_source("audio", "a", "whole", "am", {1: x}, unit_files=False)
    make_source("text", "a", "labels", "tm", {1: x[:20]}, unit_files=False)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({
        "a": {"modality": "audio", "model": "am", "sources": [{"dataset": "a", "unit": "whole"}]},
        "b": {"modality": "text", "model": "tm", "sources": [{"dataset": "a", "unit": "labels"}]},
        "params": {"num_clusters": 4, "num_restarts": 1, "batch_size": 100, "num_iterations": 1}, "seeds": [1],
    }))
    assert run(path, roots) == 0
    projection = json.loads((only_alignment(roots) / "projection.json").read_text())
    assert projection["a"]["sources"][0]["window"] is None and projection["b"]["sources"][0]["text_list"] is None
    (roots.store / "audio" / "a" / "whole" / "window.json").write_text("{broken")
    assert run(path, roots, "--dry-run") == 2
    assert "window.json is not valid JSON" in capsys.readouterr().err

def test_rerun_skips_and_keeps_the_record_of_the_fit(setup, roots):
    path, _ = setup
    assert run(path, roots) == 0
    transform = only_alignment(roots) / "seed_1" / "transform.npz"
    before = transform.stat().st_mtime_ns
    assert run(path, roots) == 0
    assert transform.stat().st_mtime_ns == before
    assert [e["status"] for e in events(roots, 1)] == ["running", "done", "skipped"]


def test_reordered_sources_reuse_the_folder_and_refit_to_the_same_weight(setup, roots, tmp_path, monkeypatch):
    path, config = setup
    assert run(path, roots, "--seed", "1") == 0
    reordered = {**config, "a": {**config["a"], "sources": list(reversed(config["a"]["sources"]))},
                 "b": {**config["b"], "sources": list(reversed(config["b"]["sources"]))}}
    path2 = tmp_path / "reordered.yaml"
    path2.write_text(yaml.safe_dump(reordered))
    assert run(path2, roots, "--seed", "1") == 0
    assert events(roots, 1)[-1]["status"] == "skipped"
    second_root = tmp_path / "second_root"
    monkeypatch.setenv("HK_ALIGNMENTS", str(second_root))
    assert align_script.main([str(path2), "--seed", "1", "--runs-dir", str(tmp_path / "runs2")]) == 0
    (name,) = [p.name for p in second_root.iterdir()]
    assert name == only_alignment(roots).name
    np.testing.assert_array_equal(Alignment.load(second_root / name / "seed_1").weight,
                                  Alignment.load(only_alignment(roots) / "seed_1").weight)


def test_same_seed_twice_gives_identical_weight(setup, roots):
    path, _ = setup
    assert run(path, roots, "--seed", "1") == 0
    first = Alignment.load(only_alignment(roots) / "seed_1").weight
    assert run(path, roots, "--seed", "1", "--overwrite") == 0
    np.testing.assert_array_equal(Alignment.load(only_alignment(roots) / "seed_1").weight, first)


def tamper_fingerprint(roots, seed=1):
    info_path = only_alignment(roots) / f"seed_{seed}" / "alignment.json"
    info = json.loads(info_path.read_text())
    info["fingerprint"]["a"][0]["layer"] = 1
    info_path.write_text(json.dumps(info))


def test_a_folder_fitted_from_something_else_is_not_skipped(setup, roots):
    path, _ = setup
    assert run(path, roots, "--seed", "1") == 0
    tamper_fingerprint(roots)
    assert run(path, roots, "--seed", "1") == 1
    last = events(roots, 1)[-1]
    assert last["status"] == "failed" and "name collision" in last["error"]


def test_changed_store_contents_are_detected(setup, roots):
    path, _ = setup
    assert run(path, roots, "--seed", "1") == 0
    meta_path = roots.store / "text" / "mk" / "labels" / "tm" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["created"] = "2026-12-01T00:00:00+00:00"
    meta_path.write_text(json.dumps(meta))
    assert run(path, roots, "--seed", "1") == 1
    assert "other store contents" in events(roots, 1)[-1]["error"]
    assert run(path, roots, "--seed", "1", "--overwrite") == 0
    assert run(path, roots, "--seed", "1") == 0


def test_an_incomplete_finished_folder_is_not_skipped(setup, roots):
    path, _ = setup
    assert run(path, roots, "--seed", "1") == 0
    (only_alignment(roots) / "seed_1" / "rows_b.parquet").unlink()
    assert run(path, roots, "--seed", "1") == 1
    assert "incomplete" in events(roots, 1)[-1]["error"]


def test_dry_run_writes_nothing_and_reports_mismatches(setup, roots, capsys):
    path, _ = setup
    assert run(path, roots, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "am.L02.mk-whole+zf-whole__tm.L05" in out and "450 rows" in out and "to fit" in out and "GB" in out
    assert not roots.alignments.exists() and not roots.runs.exists()
    assert run(path, roots, "--seed", "1") == 0
    tamper_fingerprint(roots)
    capsys.readouterr()
    assert run(path, roots, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "seed    1: MISMATCH" in out and "seed    2: to fit" in out


def test_dry_run_warns_when_the_map_is_underdetermined(roots, make_source, tmp_path, capsys):
    make_source("audio", "a", "whole", "am", {1: np.random.default_rng(0).standard_normal((40, 16))})
    make_source("text", "a", "labels", "tm", {1: np.random.default_rng(1).standard_normal((12, 32))})
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({
        "a": {"modality": "audio", "model": "am", "sources": [{"dataset": "a", "unit": "whole"}]},
        "b": {"modality": "text", "model": "tm", "sources": [{"dataset": "a", "unit": "labels"}]},
    }))
    assert run(path, roots, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "WARNING underdetermined: at most 12 pseudo-pairs" in out
    assert "clusters 12 (num_clusters 30 capped to 12: side B has 12 rows)" in out
    assert "matching about" in out and "per seed for 30 restarts on 1 worker" in out


def test_dry_run_shows_the_cluster_count_and_refuses_bad_configs_in_one_line(roots, make_source, tmp_path, capsys):
    make_source("audio", "a", "whole", "am", {1: np.random.default_rng(0).standard_normal((40, 16))})
    make_source("audio", "b", "whole", "bm", {1: np.random.default_rng(2).standard_normal((300, 16))})
    sides = {"a": {"modality": "audio", "model": "am", "sources": [{"dataset": "a", "unit": "whole"}]},
             "b": {"modality": "audio", "model": "bm", "sources": [{"dataset": "b", "unit": "whole"}]}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(sides))
    assert run(path, roots, "--dry-run") == 0
    assert "clusters 30\n" in capsys.readouterr().out  # the paper's default, no text side needed
    path.write_text(yaml.safe_dump({**sides, "params": {"num_clusters": 200}}))
    assert run(path, roots, "--dry-run") == 0
    assert "clusters 40 (num_clusters 200 capped to 40: side A has 40 rows)" in capsys.readouterr().out
    path.write_text(yaml.safe_dump({**sides, "params": {"num_clusters": None}}))
    assert run(path, roots, "--dry-run") == 2
    err = capsys.readouterr().err
    assert "num_clusters" in err and "Traceback" not in err


def test_large_cluster_counts_get_a_time_warning(roots, make_source, tmp_path, capsys):
    make_source("audio", "a", "whole", "am", {1: np.random.default_rng(0).standard_normal((200, 16))})
    make_source("text", "a", "labels", "tm", {1: np.random.default_rng(1).standard_normal((150, 32))})
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({
        "a": {"modality": "audio", "model": "am", "sources": [{"dataset": "a", "unit": "whole"}]},
        "b": {"modality": "text", "model": "tm", "sources": [{"dataset": "a", "unit": "labels"}]},
    }))
    assert run(path, roots, "--dry-run") == 0
    assert "WARNING the cluster matching alone" not in capsys.readouterr().out  # C = 30 stays under an hour
    path.write_text(path.read_text() + "params: {num_clusters: 150}\n")
    assert run(path, roots, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "clusters 150\n" in out and "WARNING the cluster matching alone" in out


def test_seed_selection(setup, roots):
    path, _ = setup
    assert run(path, roots, "--seed-index", "1") == 0
    assert sorted(p.name for p in only_alignment(roots).iterdir()) == ["projection.json", "seed_2"]
    with pytest.raises(SystemExit):
        run(path, roots, "--seed", "99")
    with pytest.raises(SystemExit):
        run(path, roots, "--seed-index", "2")


def test_a_failed_fit_leaves_no_folder_and_is_recorded(setup, roots, monkeypatch):
    import alignment_pipeline.fit

    def boom(*args, **kwargs):
        raise RuntimeError("solver exploded")

    monkeypatch.setattr(alignment_pipeline.fit, "fit_geowarp", boom)
    path, _ = setup
    assert run(path, roots) == 1
    assert not roots.alignments.exists() or not any(roots.alignments.rglob("seed_*"))
    for seed in (1, 2):  # a failed seed does not stop the next one
        assert events(roots, seed)[-1]["status"] == "failed" and "solver exploded" in events(roots, seed)[-1]["error"]


def test_a_loading_error_marks_every_pending_seed_failed(setup, roots):
    path, _ = setup
    np.save(roots.store / "audio" / "zf" / "whole" / "am" / "layer_02.npy",
            np.full((300, 8), np.nan, dtype=np.float16))
    assert run(path, roots) == 1
    for seed in (1, 2):
        assert events(roots, seed)[-1]["status"] == "failed" and "NaN" in events(roots, seed)[-1]["error"]


def test_sigterm_is_recorded_as_failed_and_stops(setup, roots, monkeypatch):
    import alignment_pipeline.fit

    def killed(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
        raise AssertionError("SIGTERM was not turned into an exception")

    monkeypatch.setattr(alignment_pipeline.fit, "fit_geowarp", killed)
    path, _ = setup
    assert run(path, roots) == 143
    assert [e["status"] for e in events(roots, 1)] == ["running", "failed"]
    assert "terminated by signal" in events(roots, 1)[-1]["error"]
    assert [e["status"] for e in events(roots, 2)] == ["failed"]  # stopped; the seed that never started is failed
    assert signal.getsignal(signal.SIGTERM) is not align_script._on_sigterm  # handler restored


def test_a_failed_write_leaves_no_partial_folder(tmp_path):
    al = Alignment(np.eye(3), np.zeros(3), np.zeros(3))
    rows = pd.DataFrame({"source": [0], "dataset": ["d"], "unit": ["u"], "row": [0], "key": ["k"]})
    bad_rows = rows.assign(row=["not a number"])
    with pytest.raises(Exception):
        write_alignment(tmp_path / "nm" / "seed_1", al, {}, rows, bad_rows)
    assert list((tmp_path / "nm").iterdir()) == []


ROWS = pd.DataFrame({"source": [0], "dataset": ["d"], "unit": ["u"], "row": [0], "key": [None]})


def test_write_does_not_replace_a_folder_another_process_finished(tmp_path):
    al = Alignment(np.eye(3), np.zeros(3), np.zeros(3))
    seed_dir = tmp_path / "nm" / "seed_1"
    seed_dir.mkdir(parents=True)
    (seed_dir / "marker").write_text("first")
    assert write_alignment(seed_dir, al, {}, ROWS, ROWS) is False
    assert (seed_dir / "marker").exists() and sorted(p.name for p in seed_dir.parent.iterdir()) == ["seed_1"]
    assert write_alignment(seed_dir, al, {}, ROWS, ROWS, overwrite=True) is True
    assert not (seed_dir / "marker").exists() and (seed_dir / "transform.npz").is_file()
    assert sorted(p.name for p in seed_dir.parent.iterdir()) == ["seed_1"]


def test_an_interrupted_overwrite_puts_the_old_result_back(tmp_path, monkeypatch):
    al = Alignment(np.eye(3), np.zeros(3), np.zeros(3))
    seed_dir = tmp_path / "nm" / "seed_1"
    seed_dir.mkdir(parents=True)
    (seed_dir / "marker").write_text("old")
    real_rename = os.rename

    def rename(src, dst):
        if ".partial" in str(src):
            raise KeyboardInterrupt
        real_rename(src, dst)

    monkeypatch.setattr(output_module.os, "rename", rename)
    with pytest.raises(KeyboardInterrupt):
        write_alignment(seed_dir, al, {}, ROWS, ROWS, overwrite=True)
    assert (seed_dir / "marker").read_text() == "old"
    assert sorted(p.name for p in seed_dir.parent.iterdir()) == ["seed_1"]


def age(path, seconds):
    os.utime(path, (time.time() - seconds, time.time() - seconds))


def test_stale_partial_folders_are_removed_and_fresh_ones_kept(tmp_path):
    seed_dir = tmp_path / "nm" / "seed_1"
    old = tmp_path / "nm" / "seed_1.partial-otherhost-1"
    fresh = tmp_path / "nm" / "seed_1.partial-otherhost-2"
    other_seed = tmp_path / "nm" / "seed_12.partial-otherhost-3"
    for d in (old, fresh, other_seed):
        d.mkdir(parents=True)
    age(old, 7200)
    age(other_seed, 7200)
    assert recover_stale(seed_dir) == {"removed": [old], "restored": None}
    assert fresh.exists() and other_seed.exists()


def test_an_abandoned_old_folder_is_restored_and_a_live_one_is_kept(tmp_path):
    seed_dir = tmp_path / "nm" / "seed_1"
    abandoned = tmp_path / "nm" / "seed_1.old-hostA-1"
    abandoned.mkdir(parents=True)
    (abandoned / "marker").write_text("previous result")
    age(abandoned, 7200)
    assert recover_stale(seed_dir)["restored"] == abandoned
    assert (seed_dir / "marker").read_text() == "previous result"
    live = tmp_path / "nm" / "seed_1.old-hostB-2"  # another process is swapping right now
    live.mkdir()
    assert recover_stale(seed_dir) == {"removed": [], "restored": None} and live.exists()
    age(live, 7200)  # abandoned while seed_1 exists: just removed
    assert recover_stale(seed_dir)["removed"] == [live] and seed_dir.exists()


def test_an_overwrite_dates_the_old_folder_to_the_swap(tmp_path, monkeypatch):
    al = Alignment(np.eye(3), np.zeros(3), np.zeros(3))
    seed_dir = tmp_path / "nm" / "seed_1"
    seed_dir.mkdir(parents=True)
    age(seed_dir, 7200)  # the previous fit is two hours old
    seen = {}
    real_rename = os.rename

    def rename(src, dst):
        if ".partial" in str(src):  # second rename: the old folder exists now; look at its age
            old = next(seed_dir.parent.glob("seed_1.old-*"))
            seen["age"] = time.time() - old.stat().st_mtime
        real_rename(src, dst)

    monkeypatch.setattr(output_module.os, "rename", rename)
    assert write_alignment(seed_dir, al, {}, ROWS, ROWS, overwrite=True)
    assert seen["age"] < 60


def test_sigterm_during_the_swap_is_held_until_the_new_folder_is_in_place(tmp_path, monkeypatch):
    al = Alignment(np.eye(3), np.zeros(3), np.zeros(3))
    seed_dir = tmp_path / "nm" / "seed_1"
    seed_dir.mkdir(parents=True)
    (seed_dir / "marker").write_text("old")
    real_rename = os.rename
    caught = []

    def rename(src, dst):
        if ".old-" in Path(dst).name:
            os.kill(os.getpid(), signal.SIGTERM)  # arrives between the two renames
        real_rename(src, dst)

    def handler(signum, frame):
        caught.append(signum)
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, handler)
    monkeypatch.setattr(output_module.os, "rename", rename)
    try:
        with pytest.raises(KeyboardInterrupt):
            write_alignment(seed_dir, al, {}, ROWS, ROWS, overwrite=True)
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert caught == [signal.SIGTERM]
    assert (seed_dir / "transform.npz").is_file() and not (seed_dir / "marker").exists()
    assert sorted(p.name for p in seed_dir.parent.iterdir()) == ["seed_1"]


def test_a_corrupt_alignment_json_is_a_mismatch_not_a_crash(setup, roots, capsys):
    path, _ = setup
    assert run(path, roots, "--seed", "1") == 0
    (only_alignment(roots) / "seed_1" / "alignment.json").write_text('{"fingerprint": ')
    assert run(path, roots, "--dry-run") == 0
    assert "MISMATCH" in capsys.readouterr().out
    assert run(path, roots, "--seed", "1") == 1 and "unreadable" in events(roots, 1)[-1]["error"]
    assert run(path, roots, "--seed", "1", "--overwrite") == 0


@pytest.mark.parametrize("text, seconds", [
    ("01:00:00", 3600), ("90", 5400), ("30:15", 1815), ("1-02", 93600), ("1-02:30", 95400), ("2-00:00:10", 172810),
    ("infinite", None),
])
def test_slurm_time_limits_are_parsed(text, seconds):
    assert align_script.slurm_seconds(text) == seconds


def test_submit_warns_when_the_matching_may_outlast_the_time_limit(roots, make_source, tmp_path, monkeypatch, capsys):
    make_source("audio", "a", "whole", "am", {1: np.random.default_rng(0).standard_normal((200, 16))})
    make_source("text", "a", "labels", "tm", {1: np.random.default_rng(1).standard_normal((60, 32))})
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({
        "a": {"modality": "audio", "model": "am", "sources": [{"dataset": "a", "unit": "whole"}]},
        "b": {"modality": "text", "model": "tm", "sources": [{"dataset": "a", "unit": "labels"}]}, "seeds": [1],
        "params": {"num_clusters": 60},
    }))
    monkeypatch.setattr(align_script.subprocess, "run", lambda cmd, **kw: type("R", (), {"returncode": 0})())
    assert run(path, roots, "--submit") == 0  # C = 60: hours of matching against the 1 h default
    assert "WARNING with C = 60 the cluster matching alone may take" in capsys.readouterr().err
    assert run(path, roots, "--submit", "--time", "7-00:00:00") == 0
    assert "WARNING" not in capsys.readouterr().err


def test_submit_builds_one_array_task_per_unfinished_seed(setup, roots, monkeypatch):
    path, _ = setup
    assert run(path, roots, "--seed", "1") == 0
    calls = []
    monkeypatch.setattr(align_script.subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd) or type("R", (), {"returncode": 0})())
    assert run(path, roots, "--submit", "--partition", "DEADLINE", "--time", "02:00:00") == 0
    (cmd,) = calls
    assert cmd[0] == "sbatch" and "--array=1" in cmd and "--partition=DEADLINE" in cmd
    assert "--comment=Collaboration results" in cmd and "--cpus-per-task=4" in cmd
    export = next(c for c in cmd if c.startswith("--export="))
    snapshot = Path(re.search(r"ALIGN_CONFIG=([^,]+)", export).group(1))
    assert snapshot.parent == record_dir(roots) and snapshot.read_text() == path.read_text()  # not the live file
    assert f"ALIGN_RUN_DATE={DATE}" in export
    assert f"ALIGN_RUNS_DIR={roots.runs.resolve()}" in export
    log = next(c for c in cmd if c.startswith("--output="))
    assert Path(log.split("=", 1)[1]).parent.is_dir()
    calls.clear()
    assert run(path, roots, "--submit", "--seed", "1") == 0 and calls == []  # seed 1 is finished
    monkeypatch.setattr(align_script.subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd) or type("R", (), {"returncode": 0})())
    assert run(path, roots, "--submit", "--test-only") == 0 and "--test-only" in calls[-1]
    assert not list(record_dir(roots).glob("config.submitted-*"))[1:]  # only the real submission's snapshot
    calls.clear()
    tamper_fingerprint(roots)
    assert run(path, roots, "--submit") == 1 and calls == []  # a mismatched folder blocks the submission
    assert run(path, roots, "--submit", "--overwrite") == 0 and "--array=0,1" in calls[0]


def test_the_script_runs_isolated_as_a_subprocess(setup, roots):
    path, _ = setup
    env = {**os.environ, "HK_WORK": str(roots.store), "HK_ALIGNMENTS": str(roots.alignments)}
    out = subprocess.run([sys.executable, "-I", str(STAGE / "scripts" / "align.py"), str(path), "--dry-run"],
                         capture_output=True, text=True, env=env, cwd="/", timeout=300)
    assert out.returncode == 0, out.stderr
    assert "am.L02.mk-whole" in out.stdout


def test_the_sbatch_script_runs_one_seed(setup, roots):
    path, _ = setup
    env = {**os.environ, "HK_WORK": str(roots.store), "HK_ALIGNMENTS": str(roots.alignments),
           "ALIGN_CONFIG": str(path), "ALIGN_RUN_DATE": DATE, "ALIGN_WORKERS": "1",
           "ALIGN_REPO": str(STAGE.parents[1]), "ALIGN_PYTHON": sys.executable, "ALIGN_OVERWRITE": "0",
           "ALIGN_RUNS_DIR": str(roots.runs), "SLURM_ARRAY_TASK_ID": "1", "SLURM_CPUS_PER_TASK": "2"}
    out = subprocess.run(["bash", str(STAGE / "scripts" / "align.sbatch")], capture_output=True, text=True,
                         env=env, timeout=600)
    assert out.returncode == 0, out.stderr
    assert sorted(p.name for p in only_alignment(roots).iterdir()) == ["projection.json", "seed_2"]
    assert "\r" not in out.stderr  # TQDM_DISABLE keeps progress bars out of the log
    assert events(roots, 2)[-1]["status"] == "done" and "-I" in events(roots, 2)[-1]["command"]


def pca_setup(roots, make_source, tmp_path):
    """Side A (48-d) wider than side B (32-d): the PCA path."""
    x = clustered(1200, 48, 3, centers=10)
    y = x[:, :32] @ random_rotation(32, 32, 4)
    make_source("audio", "w", "whole", "am", {1: x[:600]})
    make_source("text", "w", "labels", "tm", {1: y[600:]})
    path = tmp_path / "pca.yaml"
    path.write_text(yaml.safe_dump({
        "a": {"modality": "audio", "model": "am", "sources": [{"dataset": "w", "unit": "whole"}]},
        "b": {"modality": "text", "model": "tm", "sources": [{"dataset": "w", "unit": "labels"}]},
        "params": FAST, "seeds": [5],
    }))
    return path, x


def test_the_pca_path_end_to_end(roots, make_source, tmp_path):
    path, x = pca_setup(roots, make_source, tmp_path)
    assert run(path, roots) == 0
    seed_dir = only_alignment(roots) / "seed_5"
    al = Alignment.load(seed_dir)
    info = json.loads((seed_dir / "alignment.json").read_text())
    assert info["projection_applied"] and al.proj_a_components.shape == (32, 48) and al.weight.shape == (32, 32)
    assert info["pca_seconds"] >= 0
    np.testing.assert_allclose(np.linalg.norm(al.transform_a(x[:5]), axis=1), 1, atol=1e-5)


def test_thread_environment_does_not_change_the_map(roots, make_source, tmp_path):
    path, _ = pca_setup(roots, make_source, tmp_path)
    weights = []
    for threads in ("1", "8"):
        out_root = tmp_path / f"out_{threads}"
        env = {**os.environ, "HK_WORK": str(roots.store), "HK_ALIGNMENTS": str(out_root), "OMP_NUM_THREADS": threads,
               "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
        done = subprocess.run([sys.executable, "-I", str(STAGE / "scripts" / "align.py"), str(path),
                               "--runs-dir", str(tmp_path / f"runs_{threads}"), "--workers", "1" if threads == "1"
                               else "2"], env=env, capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stderr
        (name,) = [p.name for p in out_root.iterdir()]
        weights.append(Alignment.load(out_root / name / "seed_5"))
    np.testing.assert_array_equal(weights[0].weight, weights[1].weight)
    np.testing.assert_array_equal(weights[0].proj_a_components, weights[1].proj_a_components)


def wait_for(condition, timeout, process):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        if process.poll() is not None:
            return False
        time.sleep(0.01)
    return False


def test_sigterm_during_start_up_records_every_seed_as_failed(setup, roots):
    path, _ = setup
    env = {**os.environ, "HK_WORK": str(roots.store), "HK_ALIGNMENTS": str(roots.alignments)}
    process = subprocess.Popen([sys.executable, "-I", str(STAGE / "scripts" / "align.py"), str(path),
                                "--runs-dir", str(roots.runs), "--run-date", DATE], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    # the run record is written right before torch is imported: signal in that window
    assert wait_for(lambda: roots.runs.exists() and any(roots.runs.glob("*/run.json")), 120, process)
    process.send_signal(signal.SIGTERM)
    _, err = process.communicate(timeout=120)
    assert process.returncode == 143, err
    for seed in (1, 2):
        assert events(roots, seed)[-1]["status"] == "failed"
        assert "terminated" in events(roots, seed)[-1]["error"]


def test_sigterm_to_the_parent_alone_stops_spawned_workers_quickly(roots, make_source, tmp_path):
    x = clustered(4000, 16, 0, centers=12)
    make_source("audio", "big", "whole", "am", {1: x[:2000]})
    make_source("text", "big", "labels", "tm", {1: x[2000:] @ random_rotation(16, 24, 1)})
    path = tmp_path / "slow.yaml"
    path.write_text(yaml.safe_dump({
        "a": {"modality": "audio", "model": "am", "sources": [{"dataset": "big", "unit": "whole"}]},
        "b": {"modality": "text", "model": "tm", "sources": [{"dataset": "big", "unit": "labels"}]},
        "params": {"num_clusters": 20, "num_restarts": 400, "batch_size": 2000, "num_iterations": 5}, "seeds": [1],
    }))
    env = {**os.environ, "HK_WORK": str(roots.store), "HK_ALIGNMENTS": str(roots.alignments), "TQDM_DISABLE": "1"}
    process = subprocess.Popen([sys.executable, "-I", str(STAGE / "scripts" / "align.py"), str(path),
                                "--runs-dir", str(roots.runs), "--run-date", DATE, "--workers", "2"], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert wait_for(lambda: roots.runs.exists() and any(roots.runs.glob("*/seeds/seed_1.jsonl")), 180, process)
    time.sleep(3)  # inside the initialization, with the two workers running restarts
    sent = time.time()
    process.send_signal(signal.SIGTERM)  # the parent only, as `kill <pid>` does
    _, err = process.communicate(timeout=120)
    assert process.returncode == 143, err
    assert time.time() - sent < 30
    assert events(roots, 1)[-1]["status"] == "failed"


def test_no_module_of_the_stage_imports_hackatum():
    """Alignment stage v2 (fit, store, reuse) stands alone. The bridge and paper-reproduction scripts that share
    this folder are separate experiments and may use ``hackatum``."""
    own = [*(STAGE / "alignment_pipeline").rglob("*.py"), *(STAGE / "unpaired_rosetta").rglob("*.py"),
           *(STAGE / "tests").glob("*.py"), STAGE / "scripts" / "align.py", STAGE / "scripts" / "profile_fit.py"]
    assert len(own) > 10
    for py in own:
        text = py.read_text()
        assert not re.search(r"^\s*(from|import)\s+hackatum\b", text, re.M), py
