"""Run many ``run_experiment.py`` jobs unattended: parallel workers, per-job timeout, resumable.

Jobs file: one ``run_experiment.py`` argument line per row; empty lines and ``#`` comments are ignored.

    # tier 3
    --dataset zebra_finch --audio-encoder beats --text-encoder qwen3-emb-4b --text-set descriptions_v1 \
--method geowarp --seed 0 --no-per-clip --tag t3

    python -I deprecated/scripts/run_queue.py jobs/night.txt --workers 4 --threads 2 --timeout 1800

State lives next to the jobs file:

- ``<jobs>.state/<key>.done``   marker (JSON) of a finished job; ``key`` = hash of the normalised argument line.
  A job with a marker is skipped, so the queue can be re-invoked with a longer jobs file and only runs new lines.
  Failed / timed-out jobs get ``<key>.failed`` and are skipped too, unless ``--retry-failed``.
- ``<jobs>.state/<key>.out``    stdout + stderr of the job.
- ``<jobs>.state/<key>.claim``  held while a job runs (pid inside), so two queue processes on the same jobs file
  never run the same job twice; a claim of a dead process is taken over.
- ``<jobs>.log``                one tab-separated line per finished job, appended:
  ``time  status  seconds  key  headline metrics  argument line``.

Every job runs in its own process group with ``HK_BLAS_THREADS`` / ``OMP_NUM_THREADS`` / ... set to ``--threads``;
a job that exceeds ``--timeout`` is killed (whole group) and logged as ``timeout``. A failing job never stops the
queue. Cores used = workers x threads (x ``num_workers`` if a geowarp job sets that parameter itself).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HEADLINE = re.compile(r"^\[(?P<run>[^\]]+)\] (?P<level>\S+): (?P<metrics>acc=.*)$")
THREAD_VARS = ("HK_BLAS_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

_log_lock = threading.Lock()
_children: dict[int, subprocess.Popen] = {}
_stop = threading.Event()


def job_key(args: list[str]) -> str:
    return hashlib.sha1(" ".join(args).encode()).hexdigest()[:12]


def read_jobs(path: Path) -> list[tuple[str, list[str]]]:
    """``[(key, args)]`` in file order, duplicates (same normalised line) dropped."""
    jobs, seen = [], set()
    for line in path.read_text().splitlines():
        args = shlex.split(line, comments=True)
        if not args:
            continue
        key = job_key(args)
        if key not in seen:
            seen.add(key)
            jobs.append((key, args))
    return jobs


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(state: Path, key: str) -> bool:
    """Atomically take the job; a claim left behind by a dead process is replaced."""
    path = state / f"{key}.claim"
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int(path.read_text().strip() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid and _alive(pid):
                return False
            path.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        return True
    return False


def headline(text: str) -> str:
    out = []
    for line in text.splitlines():
        m = HEADLINE.match(line.strip())
        if m:
            out.append(f"{m['level']}: {m['metrics']}")
    return " | ".join(out)


def _kill(proc: subprocess.Popen) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue


def run_job(key: str, args: list[str], a, state: Path, log: Path) -> str:
    if _stop.is_set():
        return "not_run"
    if not claim(state, key):
        return "claimed_elsewhere"
    done, failed, out_path = state / f"{key}.done", state / f"{key}.failed", state / f"{key}.out"
    try:
        if done.exists():  # finished by another queue process in the meantime
            return "skipped"
        env = dict(os.environ)
        for v in THREAD_VARS:
            env[v] = str(a.threads)
        cmd = [a.python, "-I", str(a.runner), *args]
        t0 = time.time()
        status = "ok"
        with open(out_path, "w") as out:
            out.write("$ " + shlex.join(cmd) + "\n")
            out.flush()
            try:
                proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=REPO, env=env,
                                        start_new_session=True)
            except OSError as e:
                out.write(f"could not start: {e}\n")
                proc, status = None, "failed(start)"
            if proc is not None:
                _children[proc.pid] = proc
                try:
                    rc = proc.wait(timeout=a.timeout)
                    if _stop.is_set():
                        status = "interrupted"
                    elif rc != 0:
                        status = f"failed({rc})"
                except subprocess.TimeoutExpired:
                    _kill(proc)
                    status = "timeout"
                finally:
                    _children.pop(proc.pid, None)
        seconds = time.time() - t0
        if status == "interrupted":
            return status
        head = headline(out_path.read_text(errors="replace"))
        marker = {"status": status, "seconds": round(seconds, 1), "args": args, "headline": head,
                  "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (done if status == "ok" else failed).write_text(json.dumps(marker, indent=1))
        if status == "ok":
            failed.unlink(missing_ok=True)
        line = "\t".join([marker["finished"], status, f"{seconds:.1f}", key, head or "-", shlex.join(args)])
        with _log_lock:
            with open(log, "a") as f:
                f.write(line + "\n")
            print(line, flush=True)
        return status
    finally:
        (state / f"{key}.claim").unlink(missing_ok=True)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jobs", type=Path, help="jobs file: one run_experiment.py argument line per row")
    p.add_argument("--workers", type=int, default=4, help="parallel jobs (default 4)")
    p.add_argument("--threads", type=int, default=int(os.environ.get("HK_BLAS_THREADS", "2")),
                   help="BLAS/OpenMP threads per job (default $HK_BLAS_THREADS or 2)")
    p.add_argument("--timeout", type=float, default=1800, help="seconds per job (default 1800)")
    p.add_argument("--retry-failed", action="store_true", help="run failed / timed-out jobs again")
    p.add_argument("--dry-run", action="store_true", help="only list what would run")
    p.add_argument("--log", type=Path, default=None, help="default: <jobs>.log")
    p.add_argument("--state-dir", type=Path, default=None, help="default: <jobs>.state/")
    p.add_argument("--runner", type=Path, default=REPO / "deprecated" / "scripts" / "run_experiment.py")
    p.add_argument("--python", default=sys.executable)
    a = p.parse_args(argv)

    jobs = read_jobs(a.jobs)
    state = a.state_dir or a.jobs.with_name(a.jobs.name + ".state")
    log = a.log or a.jobs.with_name(a.jobs.name + ".log")
    state.mkdir(parents=True, exist_ok=True)
    todo, n_done, n_failed = [], 0, 0
    for key, args in jobs:
        if (state / f"{key}.done").exists():
            n_done += 1
        elif (state / f"{key}.failed").exists() and not a.retry_failed:
            n_failed += 1
        else:
            todo.append((key, args))
    print(f"{len(jobs)} jobs: {n_done} done, {n_failed} failed earlier (skipped), {len(todo)} to run "
          f"[{a.workers} workers x {a.threads} threads, timeout {a.timeout:.0f}s]", flush=True)
    counts: dict[str, int] = {"skipped_done": n_done, "skipped_failed": n_failed}
    if a.dry_run:
        for key, args in todo:
            print(key, shlex.join(args))
        return counts

    def stop(signum, frame):
        _stop.set()
        for proc in list(_children.values()):
            _kill(proc)

    old = {}
    if threading.current_thread() is threading.main_thread():
        old = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        with ThreadPoolExecutor(max(1, a.workers)) as pool:
            for status in pool.map(lambda j: _safe(j, a, state, log), todo):
                status = status.split("(")[0]
                counts[status] = counts.get(status, 0) + 1
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    print("queue finished:", json.dumps(counts), flush=True)
    return counts


def _safe(job, a, state, log) -> str:
    try:
        return run_job(job[0], job[1], a, state, log)
    except Exception as e:  # the queue itself must never die because of one job
        print(f"queue error on {job[0]}: {e!r}", flush=True)
        return "queue_error"


if __name__ == "__main__":
    main()
