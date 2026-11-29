"""Queue runner and results summary: tiny fake runner, no GPU / shared storage."""

import importlib.util
import json

import pytest

from hackatum.paths import REPO_ROOT

FAKE_RUNNER = '''
import sys, time
a = sys.argv[1:]
if "--fail" in a:
    sys.exit(3)
if "--sleep" in a:
    time.sleep(float(a[a.index("--sleep") + 1]))
print(f"[fake_{a[1]}] species: acc=0.500 top3=0.700 mean=0.400 cluster=0.300 chance=0.125 p_rot=0.010 "
      f"p_shuf=0.020 gate=True")
with open(sys.argv[0] + ".calls", "a") as f:
    f.write(" ".join(a) + "\\n")
'''


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "deprecated" / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def queue(tmp_path):
    runner = tmp_path / "fake_runner.py"
    runner.write_text(FAKE_RUNNER)
    jobs = tmp_path / "jobs.txt"

    def run(lines, *extra):
        jobs.write_text("\n".join(lines) + "\n")
        counts = _load("run_queue").main([str(jobs), "--runner", str(runner), "--workers", "2", "--threads", "1",
                                          "--timeout", "3", *extra])
        calls = (tmp_path / "fake_runner.py.calls")
        return counts, (calls.read_text().splitlines() if calls.exists() else [])

    run.log = lambda: (tmp_path / "jobs.txt.log").read_text().splitlines()
    run.state = tmp_path / "jobs.txt.state"
    return run


def test_queue_runs_skips_and_survives_failures(queue):
    lines = ["# comment", "--job a", "", "--job b --fail", "--job c --sleep 30   # too slow", "--job a"]
    counts, calls = queue(lines)
    assert counts.get("ok") == 1 and counts.get("failed") == 1 and counts.get("timeout") == 1
    assert calls == ["--job a"]
    log = [ln.split("\t") for ln in queue.log()]
    assert sorted(ln[1] for ln in log) == ["failed(3)", "ok", "timeout"]
    ok = next(ln for ln in log if ln[1] == "ok")
    assert "acc=0.500" in ok[4] and "gate=True" in ok[4] and ok[5] == "--job a" and float(ok[2]) < 3
    assert len(list(queue.state.glob("*.done"))) == 1 and len(list(queue.state.glob("*.failed"))) == 2
    assert not list(queue.state.glob("*.claim"))

    # longer jobs file: only the new line runs; done and failed jobs are skipped
    counts, calls = queue(lines + ["--job d"])
    assert counts == {"skipped_done": 1, "skipped_failed": 2, "ok": 1}
    assert calls == ["--job a", "--job d"] and len(queue.log()) == 4

    # --retry-failed runs the failed ones again (the repaired one now passes)
    counts, calls = queue(["--job a", "--job b --fail", "--job d"], "--retry-failed")
    assert counts == {"skipped_done": 2, "skipped_failed": 0, "failed": 1}
    marker = json.loads(next(queue.state.glob("*.done")).read_text())
    assert marker["status"] == "ok" and marker["args"][0] == "--job"


def test_queue_respects_foreign_claim(queue):
    import os

    rq = _load("run_queue")
    queue.state.mkdir(parents=True)
    (queue.state / f"{rq.job_key(['--job', 'x'])}.claim").write_text(str(os.getpid()))  # a live process holds it
    (queue.state / f"{rq.job_key(['--job', 'y'])}.claim").write_text("999999999")  # stale claim
    counts, calls = queue(["--job x", "--job y"])
    assert calls == ["--job y"] and counts.get("claimed_elsewhere") == 1


def _result(method, seed, acc, gate, tag=None, params=None, oracle=False):
    run_id = f"2026-11-28T00-00_toy_enc_tenc_{method}_s{seed}_fit" + (f"_{tag}" if tag else "")
    m = {"acc": acc, "acc_top3": acc + 0.1, "acc_mean": acc, "cluster_acc": acc, "chance": 0.125, "n_classes": 8,
         "n_clips": 100, "p_value": 0.02 if gate else 0.5, "p_shuffled_acc": 0.02 if gate else 0.6, "gate": gate}
    return {"run_id": run_id, "dataset": "toy", "audio_encoder": "enc", "audio_variant": "resample", "layer": 4,
            "text_encoder": "tenc", "text_set": "v1", "method": method, "seed": seed, "params": params or {},
            "split": "fit", "oracle": oracle, "metrics": {"species": m}, "seconds": 1.0,
            "baselines": {"random_rotation": {"species": {"acc": {"mean": 0.12}}},
                          "shuffled_text": {"species": {"acc": {"mean": 0.13}}}}}


def test_summarize_results(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    runs = [_result("geowarp", s, a, True, params={"num_clusters": 8}) for s, a in enumerate([0.8, 0.9, 1.0])]
    runs += [_result("geowarp", 0, 0.2, False, tag="t1", params={"num_clusters": 8}),
             _result("geowarp", 1, 0.4, True, tag="t1", params={"num_clusters": 8}),
             _result("procrustes_full", 0, 0.95, True, oracle=True)]
    for i, r in enumerate(runs):
        (res / f"r{i}.json").write_text(json.dumps(r))
    (res / "broken.json").write_text("{")
    df = _load("summarize_results").main(["--results", str(res)])
    assert len(df) == 3 and (res / "summary.csv").exists()
    g = df[(df.method == "geowarp") & (df.tag == "")].iloc[0]
    assert g.n_seeds == 3 and abs(g.acc - 0.9) < 1e-9 and abs(g.acc_std - 0.0816) < 1e-3 and g.gate
    assert g.params == "num_clusters=8" and abs(g.null_rot_acc - 0.12) < 1e-9 and g.p_rot_max == 0.02
    t1 = df[df.tag == "t1"].iloc[0]
    assert t1.n_seeds == 2 and not t1.gate and t1.gate_runs == "1/2" and t1.p_rot_max == 0.5
    full = df[df.method == "procrustes_full"].iloc[0]
    assert full.oracle and not full.gate  # one seed only
    md = (res / "summary.md").read_text()
    assert "90.0 ± 8.2" in md and "PASS" in md and md.count("\n| toy") == 3
