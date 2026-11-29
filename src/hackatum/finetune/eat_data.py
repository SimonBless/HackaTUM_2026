"""Training data for EAT continued pretraining, in the format the official EAT/fairseq loader reads.

EAT's `FileAudioDataset` reads a `train.tsv`: first line = root dir, then `<relative path>\t<n_samples>`.
A path of the form `shard.zip:<byte offset>:<byte length>` is read straight out of an *uncompressed* zip
(fairseq `parse_path` / `read_from_stored_zip`). The MeerKAT release zip is deflate-compressed, so it cannot be used
directly. We repack the clips once as FLAC into a few stored (uncompressed) zip shards: few files, random access,
about 1/4 of the PCM size, nothing extracted into loose files.

Which clips: every 10 s MeerKAT clip whose id is NOT a `source_clip` of the evaluation manifest (fit, heldout and the
unlabelled demo clips). No label, annotation or event information is used for the selection.
"""

import io
import json
import multiprocessing as mp
import struct
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEED = 0
LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")  # zip local file header (30 bytes)


def member_data_span(zpath: Path, info: zipfile.ZipInfo) -> tuple[int, int]:
    """Byte offset and length of a stored member's data (after its local header)."""
    with open(zpath, "rb") as f:
        f.seek(info.header_offset)
        h = LOCAL_HEADER.unpack(f.read(LOCAL_HEADER.size))
        if h[0] != b"PK\x03\x04":
            raise ValueError(f"{zpath}: bad local header for {info.filename}")
        name_len, extra_len = h[9], h[10]
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{zpath}: {info.filename} is compressed; shards must be ZIP_STORED")
    return info.header_offset + LOCAL_HEADER.size + name_len + extra_len, info.compress_size


def select_sources(all_sources: list[str], excluded: set[str], limit: int | None = None, seed: int = SEED) -> list[str]:
    """All sources minus the excluded ones, in a seeded random order (so shards are balanced and --limit is a
    random subset, not the first N of the zip)."""
    keep = sorted(s for s in all_sources if s not in excluded)
    rng = np.random.default_rng(seed)
    keep = [keep[i] for i in rng.permutation(len(keep))]
    return keep[:limit] if limit else keep


def _write_shard(args) -> list[tuple[str, int, int, int]]:
    """Re-encode one chunk of sources as FLAC into one stored zip. Returns (src, offset, length, n_samples)."""
    import soundfile as sf

    src_zip, prefix, sources, shard_path = args
    shard_path = Path(shard_path)
    tmp = shard_path.with_suffix(".zip.part")
    n_samples = {}
    with zipfile.ZipFile(src_zip) as zin, zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zout:
        for s in sources:
            raw = zin.read(f"{prefix}wav/08000Hz/{s}.wav")
            info = sf.info(io.BytesIO(raw))
            x, sr = sf.read(io.BytesIO(raw), dtype="int32" if info.subtype == "PCM_24" else "int16")
            if x.ndim > 1:
                raise ValueError(f"{s}: expected mono, got {x.shape}")
            buf = io.BytesIO()
            sf.write(buf, x, sr, format="FLAC", subtype="PCM_24" if info.subtype == "PCM_24" else "PCM_16")
            zout.writestr(f"{s}.flac", buf.getvalue())
            n_samples[s] = len(x)
    tmp.rename(shard_path)
    out = []
    with zipfile.ZipFile(shard_path) as z:
        for info in z.infolist():
            off, length = member_data_span(shard_path, info)
            out.append((info.filename[:-5], off, length, n_samples[info.filename[:-5]]))
    return out


def build(src_zip: Path, out_dir: Path, excluded: set[str], all_sources: list[str], shards: int = 32,
          workers: int = 16, limit: int | None = None, zip_prefix: str = "") -> dict:
    """Write out_dir/shards/shard_XXX.zip + out_dir/train.tsv + out_dir/build_info.json."""
    out_dir = Path(out_dir)
    (out_dir / "shards").mkdir(parents=True, exist_ok=True)
    sources = select_sources(all_sources, excluded, limit)
    shards = max(1, min(shards, len(sources)))
    chunks = [sources[i::shards] for i in range(shards)]
    jobs = [(str(src_zip), zip_prefix, c, str(out_dir / "shards" / f"shard_{i:03d}.zip")) for i, c in enumerate(chunks)]
    rows = []
    with mp.get_context("spawn").Pool(max(1, min(workers, len(jobs)))) as p:
        for i, r in enumerate(p.imap_unordered(_write_shard, jobs)):
            rows += r
            print(f"  shard {i + 1}/{len(jobs)} done", flush=True)
    by_src = {r[0]: r for r in rows}
    lines = []
    for i, c in enumerate(chunks):
        for s in c:
            _, off, length, n = by_src[s]
            lines.append(f"shards/shard_{i:03d}.zip:{off}:{length}\t{n}")
    write_tsv(out_dir / "train.tsv", out_dir, lines)
    info = {
        "source_zip": str(src_zip),
        "n_clips": len(lines),
        "n_excluded_sources": len(excluded),
        "n_available_sources": len(all_sources),
        "limit": limit,
        "seed": SEED,
        "shards": shards,
        "format": "FLAC (original PCM_16/PCM_24, 8 kHz mono) in ZIP_STORED shards",
        "selection": "all clips except source clips of the evaluation manifest (fit, heldout, unlabelled demo)",
        "total_hours": round(sum(int(l.rsplit("\t", 1)[1]) for l in lines) / 8000 / 3600, 2),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "build_info.json").write_text(json.dumps(info, indent=2))
    return info


def write_tsv(path: Path, root: Path, lines: list[str]) -> None:
    Path(path).write_text(f"{Path(root).resolve()}\n" + "\n".join(lines) + "\n")


def rewrite_root(tsv_in: Path, tsv_out: Path, new_root: Path) -> None:
    """Copy a train.tsv with a different root line (data moved to another machine)."""
    lines = Path(tsv_in).read_text().splitlines()[1:]
    write_tsv(tsv_out, new_root, lines)


def read_entry(root: Path, rel: str) -> tuple[np.ndarray, int]:
    """Read one tsv entry the way fairseq does (used by tests and the norm check)."""
    import soundfile as sf

    path, off, length = rel.rsplit(":", 2)
    with open(Path(root) / path, "rb") as f:
        f.seek(int(off))
        data = f.read(int(length))
    return sf.read(io.BytesIO(data), dtype="float32")
