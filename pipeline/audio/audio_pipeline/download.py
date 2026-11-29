"""Shared helpers for the pinned, verified downloads in scripts/download_models.py and scripts/download_datasets.py.

curl resumes partial files (-C -), so every download can be re-run after an interruption. Each helper returns rows
(local path, source, bytes, checksum note, ok) for the MANIFEST.md of the target folder.
"""

import getpass
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

Row = tuple[str, str, int, str, bool]
USER_AGENT = "hackatum-downloader/1.0"


def curl(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-fL", "--retry", "5", "--retry-delay", "10", "-C", "-", "-sS", "-A", USER_AGENT,
                    "-o", str(dest), url], check=True)


def digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def get_json(url: str, tries: int = 5) -> dict:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req) as r:
                return json.load(r)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(30 * (attempt + 1))
    raise AssertionError


def fetch(url: str, dest: Path, size: int | None) -> None:
    """Download unless the file already has the expected size."""
    if dest.exists() and size is not None and dest.stat().st_size == size:
        return
    print(f"downloading {url}" + (f" ({size / 1e9:.2f} GB)" if size else ""), flush=True)
    curl(url, dest)


def hf_repo(root: Path, folder: str, repo: str, commit: str, keep=None, kind: str = "models") -> list[Row]:
    """All files of a Hugging Face repo at a pinned commit (or only `keep`, a set of names or a predicate).

    kind: "models" or "datasets". LFS files are checked against their sha256, others by size."""
    info = get_json(f"https://huggingface.co/api/{kind}/{repo}/revision/{commit}?blobs=true")
    prefix = "" if kind == "models" else "datasets/"
    rows = []
    for sibling in info["siblings"]:
        name = sibling["rfilename"]
        if keep is not None and not (keep(name) if callable(keep) else name in keep):
            continue
        dest = root / folder / name
        size = sibling.get("size")
        fetch(f"https://huggingface.co/{prefix}{repo}/resolve/{commit}/{name}", dest, size)
        ok = dest.stat().st_size == size
        sha = (sibling.get("lfs") or {}).get("sha256")
        if ok and sha:
            ok = digest(dest, "sha256") == sha
        rows.append((f"{folder}/{name}", f"hf:{repo}@{commit[:10]}", dest.stat().st_size,
                     f"sha256 {sha}" if sha else "size only", ok))
    return rows


def hf_files(root: Path, folder: str, repo: str, commit: str, paths: list[str], kind: str = "datasets") -> list[Row]:
    """Named files of a Hugging Face repo, without listing the whole repo (for very large repos)."""
    prefix = "" if kind == "models" else "datasets/"
    info = {}
    for i in range(0, len(paths), 200):  # sizes and sha256 from the paths-info endpoint
        body = json.dumps({"paths": paths[i:i + 200]}).encode()
        req = urllib.request.Request(f"https://huggingface.co/api/{kind}/{repo}/paths-info/{commit}", data=body,
                                     headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})
        with urllib.request.urlopen(req) as r:
            info.update({x["path"]: x for x in json.load(r)})
    rows = []
    for name in paths:
        x = info[name]
        dest = root / folder / name
        fetch(f"https://huggingface.co/{prefix}{repo}/resolve/{commit}/{name}", dest, x["size"])
        sha = (x.get("lfs") or {}).get("oid")
        ok = dest.stat().st_size == x["size"] and (not sha or digest(dest, "sha256") == sha)
        rows.append((f"{folder}/{name}", f"hf:{repo}@{commit[:10]}", dest.stat().st_size,
                     f"sha256 {sha}" if sha else "size only", ok))
    return rows


def hf_lfs_repo(root: Path, folder: str, repo: str, commit: str, kind: str = "datasets", workers: int = 16,
                batch: int = 500) -> list[Row]:
    """A whole Hugging Face repo with very many small LFS files (DogSpeak: 77k WAVs) at a pinned commit.

    Fetching each file through /resolve or huggingface_hub costs one or more Hub requests per file and hits the
    Hub's rate limit (1000 API requests per 5 minutes) after about 900 files. Here the file list comes from the
    paginated tree API (1000 files per request) and the download links from the git-LFS batch API (`batch` files
    per request); the files themselves come from the CDN. Resumable: files that already have the right size are
    skipped. Every LFS file is checked against its sha256. One summary row plus a row per failed file."""
    from concurrent.futures import ThreadPoolExecutor

    prefix = "" if kind == "models" else f"{kind}/"
    headers = {"User-Agent": USER_AGENT}
    files, url = [], f"https://huggingface.co/api/{kind}/{repo}/tree/{commit}?recursive=true&limit=1000"
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
            files += [f for f in json.load(r) if f["type"] == "file"]
            link = r.headers.get("Link", "")
        url = link[link.index("<") + 1:link.index(">")] if 'rel="next"' in link else None
    dest = root / folder
    for f in files:  # the few plain git files (README, metadata.csv)
        if not f.get("lfs"):
            fetch(f"https://huggingface.co/{prefix}{repo}/resolve/{commit}/{f['path']}", dest / f["path"], f["size"])
    todo = [f for f in files if f.get("lfs") and not ((dest / f["path"]).exists()
                                                       and (dest / f["path"]).stat().st_size == f["size"])]
    print(f"{repo}: {len(files)} files, {len(todo)} to download", flush=True)

    def get(job):
        f, action = job
        target = dest / f["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                req = urllib.request.Request(action["href"], headers={**headers, **action.get("header", {})})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if hashlib.sha256(data).hexdigest() != f["lfs"]["oid"]:
                    raise ValueError("sha256 mismatch")
                tmp = target.with_name(target.name + ".part")
                tmp.write_bytes(data)
                os.replace(tmp, target)
                return None
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                time.sleep(5 * (attempt + 1))
        return f["path"], err

    failed = {}
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(todo), batch):
            part = {}                                   # oid -> files (clips with identical audio share one oid)
            for f in todo[i:i + batch]:
                part.setdefault(f["lfs"]["oid"], []).append(f)
            body = json.dumps({"operation": "download", "transfers": ["basic"], "hash_algo": "sha256",
                               "objects": [{"oid": o, "size": fs[0]["size"]} for o, fs in part.items()]}).encode()
            req = urllib.request.Request(f"https://huggingface.co/{prefix}{repo}.git/info/lfs/objects/batch", data=body,
                                         headers={**headers, "Accept": "application/vnd.git-lfs+json",
                                                  "Content-Type": "application/vnd.git-lfs+json"})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        objects = json.load(r)["objects"]
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(60 * (attempt + 1))
            jobs = [(f, o["actions"]["download"]) for o in objects if "actions" in o for f in part[o["oid"]]]
            failed.update({f["path"]: str(o.get("error")) for o in objects if "actions" not in o for f in part[o["oid"]]})
            failed.update(x for x in pool.map(get, jobs) if x)
            print(f"{repo}: {min(i + batch, len(todo))}/{len(todo)} files, {len(failed)} failed", flush=True)
    bad, total = [], 0
    for f in files:  # final check of everything on disk (LFS files downloaded above were hashed there)
        local = dest / f["path"]
        ok = local.exists() and local.stat().st_size == f["size"] and f["path"] not in failed
        total += local.stat().st_size if local.exists() else 0
        if not ok:
            bad.append((f"{folder}/{f['path']}", f"hf:{repo}@{commit[:10]}", 0, failed.get(f["path"], "missing"), False))
    return [(f"{folder}/ ({len(files) - len(bad)} of {len(files)} files)", f"hf:{repo}@{commit[:10]}", total,
             "sha256 per file at download (HF LFS), others by size", not bad)] + bad[:50]


def zenodo(root: Path, folder: str, record: str) -> list[Row]:
    """All files of a Zenodo record, checked against Zenodo's checksum (md5)."""
    info = get_json(f"https://zenodo.org/api/records/{record}")
    rows = []
    for f in info["files"]:
        dest = root / folder / f["key"]
        fetch(f["links"]["self"], dest, f["size"])
        algorithm, expected = f["checksum"].split(":", 1)
        ok = dest.stat().st_size == f["size"] and digest(dest, algorithm) == expected
        rows.append((f"{folder}/{f['key']}", f"zenodo:{record}", dest.stat().st_size, f"{algorithm} {expected}", ok))
    return rows


def direct(root: Path, local: str, url: str, algorithm=None, expected=None, size=None) -> list[Row]:
    dest = root / local
    fetch(url, dest, size)
    ok = size is None or dest.stat().st_size == size
    value = digest(dest, algorithm or "sha256")
    if ok and expected:
        ok = value == expected
    return [(local, url, dest.stat().st_size, f"{algorithm or 'sha256'} {value}" + (" (verified)" if expected else ""),
             ok)]


def write_manifest(root: Path, title: str, intro: str, rows: list[Row]) -> None:
    """Merge rows into <root>/MANIFEST.md: rows for files not touched in this run are kept as they were.

    MANIFEST.md belongs to whoever created it; other group members write MANIFEST.<user>.md next to it instead."""
    path = root / "MANIFEST.md"
    if path.exists() and not os.access(path, os.W_OK):
        path = root / f"MANIFEST.{getpass.getuser()}.md"
        print(f"{root / 'MANIFEST.md'} is not writable; writing {path}", flush=True)
    new = {r[0]: r for r in rows if r[4]}
    old = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("| `"):
                local = line.split("`")[1]
                if local not in new and local not in {r[0] for r in rows}:
                    old.append(line)
    lines = [f"# {title}", "", intro, "", "| File | Source | Bytes | Checksum |", "|---|---|---|---|"]
    lines += old + [f"| `{a}` | {b} | {c:,} | {d} |" for a, b, c, d, _ in new.values()]
    failures = [r for r in rows if not r[4]]
    if failures:
        lines += ["", "## FAILED verification", ""] + [f"- `{a}` ({b}): {d}" for a, b, _, d, _ in failures]
    path.write_text("\n".join(lines) + "\n")
