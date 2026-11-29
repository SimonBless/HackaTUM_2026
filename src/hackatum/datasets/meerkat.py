"""MeerKAT (animal2vec release 2024-06-12): 384,592 ten-second 8 kHz clips in one 24 GB zip
(`wav/08000Hz/<id>.wav`, labels in `lbl/08000Hz/<id>.h5`). Members are read in-stream, the zip is never extracted.

Step 1 (index): every h5 is scanned once (parallel) into an event table, cached at
WORK/index/meerkat_events.parquet + meerkat_clips.parquet (re-used on later runs).

Step 2a (labelled subset, split fit/heldout): clips = individual labelled call *segments*.
- call_type = raw MeerKAT label code. Only vocal call types are used: cc, sn, soc, al, agg, mo, ld.
  Excluded on purpose: `synch` and `beep` (technical sync signals), `eating` (non-vocal), `oth` (unclassified
  call, not a call type).
- Candidate events: not truncated at the 10 s clip edge, duration <= 2 s, exact duplicate events removed.
- Window: event centred, length = clamp(event duration + 2 x 0.1 s context, 0.5 s, 2.0 s), shifted to stay
  inside the 10 s clip (real surrounding audio, no zero padding).
- Clean: no event of any *other* label (incl. excluded ones) overlaps the window; same-label overlaps allowed.
- Balance: seeded shuffle, at most 2 events per (source clip, call type), then up to 300 per call type.
- split (frozen, seed 0): 80/20 stratified by call_type, grouped by source 10 s clip. The release has no recording,
  session or individual metadata (ids are random), so the 10 s clip is the strongest grouping available; clips from
  the same session may still fall in both splits. caller_id = "" (no
  individual IDs); `focal` (1 = collar wearer) is kept as an extra column.

Step 2b (unlabelled demo set, split "unlabelled", labels empty): 2000 random clips whose h5 has no events. Note:
"no events" means "not annotated", not "silent". From each, the 2 s window with the highest RMS of the first
difference (crude high-pass, ignores wind rumble) is kept, so demo clips have a similar length to the labelled ones.
"""

import io
import multiprocessing as mp
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import soundfile as sf

from hackatum.datasets.common import grouped_stratified_split, make_dir, write_wav
from hackatum.paths import AUDIO_CACHE, DATASETS, WORK

NAME = "meerkat"
ZIP = DATASETS / "meerkat" / "MeerKAT_10s_2024-06-12.zip"
INDEX_DIR = WORK / "index"
CALL_TYPES = ("cc", "sn", "soc", "al", "agg", "mo", "ld")
EXCLUDED = {"synch": "technical sync marker", "beep": "technical sync beep", "eating": "non-vocal",
            "oth": "unclassified call"}
CLIP_S = 10.0
CONTEXT_S, MIN_S, MAX_S = 0.1, 0.5, 2.0
PER_CLASS, PER_SOURCE_CLASS = 300, 2
N_UNLABELLED, UNLABELLED_S = 2000, 2.0
EDGE_EPS = 1e-3
LBL_DIR = "lbl/08000Hz/"
SEED = 0


# ---------------------------------------------------------------- index
def _scan(args):
    zpath, names = args
    ev, cl = [], []
    with zipfile.ZipFile(zpath) as z:
        for n in names:
            cid = n.rsplit("/", 1)[1][:-3]
            with h5py.File(io.BytesIO(z.read(n)), "r") as f:
                d = {k: f[k][()] for k in f.keys()}
            lbl = d.get("lbl", np.array([]))
            ne = 0 if lbl.dtype.kind == "f" else len(lbl)
            cl.append((cid, ne))
            for i in range(ne):
                lb = lbl[i].decode() if isinstance(lbl[i], bytes) else str(lbl[i])
                ev.append((cid, lb, int(d["lbl_cat"][i]), int(d["foc"][i]),
                           float(d["start_time_lbl"][i]), float(d["end_time_lbl"][i])))
    return ev, cl


def build_index(zpath: Path = ZIP, index_dir: Path = INDEX_DIR, workers: int = 12, rebuild: bool = False):
    ev_p, cl_p = Path(index_dir) / "meerkat_events.parquet", Path(index_dir) / "meerkat_clips.parquet"
    if ev_p.exists() and cl_p.exists() and not rebuild:
        return pd.read_parquet(ev_p), pd.read_parquet(cl_p)
    with zipfile.ZipFile(zpath) as z:
        names = sorted(n for n in z.namelist() if LBL_DIR in n and n.endswith(".h5"))
    chunks = [(str(zpath), names[i:i + 2000]) for i in range(0, len(names), 2000)]
    EV, CL = [], []
    with mp.get_context("spawn").Pool(min(workers, len(chunks))) as p:
        for k, (e, c) in enumerate(p.imap_unordered(_scan, chunks)):
            EV += e
            CL += c
            if k % 20 == 0:
                print(f"  index {k}/{len(chunks)}", flush=True)
    ev = pd.DataFrame(EV, columns=["src", "lbl", "lbl_cat", "foc", "t0", "t1"])
    cl = pd.DataFrame(CL, columns=["src", "n_events"])
    make_dir(index_dir)
    ev.to_parquet(ev_p, index=False)
    cl.to_parquet(cl_p, index=False)
    return ev, cl


# ---------------------------------------------------------------- selection
def select_segments(ev: pd.DataFrame, seed: int = SEED, per_class: int = PER_CLASS) -> pd.DataFrame:
    ev = ev.drop_duplicates(["src", "lbl", "t0", "t1"]).reset_index(drop=True)
    dur = ev.t1 - ev.t0
    cand = ev[ev.lbl.isin(CALL_TYPES) & (ev.t0 > EDGE_EPS) & (ev.t1 < CLIP_S - EDGE_EPS) & (dur > 0) & (dur <= MAX_S)].copy()
    length = np.clip(cand.t1 - cand.t0 + 2 * CONTEXT_S, MIN_S, MAX_S)
    w0 = np.clip((cand.t0 + cand.t1) / 2 - length / 2, 0.0, CLIP_S - length)
    cand["w0"], cand["w1"] = w0, w0 + length
    # clean: no other-label event overlaps the window
    by_src = {s: g[["lbl", "t0", "t1"]].to_numpy() for s, g in ev[ev.src.isin(cand.src)].groupby("src")}
    clean = []
    for src, lbl, a, b in zip(cand.src, cand.lbl, cand.w0, cand.w1):
        o = by_src[src]
        clean.append(not np.any((o[:, 0] != lbl) & (o[:, 1].astype(float) < b) & (o[:, 2].astype(float) > a)))
    cand = cand[np.array(clean, dtype=bool)]
    cand = cand.sample(frac=1.0, random_state=seed)
    cand = cand.groupby(["src", "lbl"], sort=False).head(PER_SOURCE_CLASS)
    cand = cand.groupby("lbl", sort=False).head(per_class)
    return cand.sort_values(["src", "t0"]).reset_index(drop=True)


def _best_window(x: np.ndarray, sr: int, length_s: float) -> int:
    n = int(round(length_s * sr))
    if len(x) <= n:
        return 0
    e = np.concatenate([[0.0], np.cumsum(np.diff(x, prepend=x[0]).astype(np.float64) ** 2)])
    hop = sr // 10
    starts = np.arange(0, len(x) - n + 1, hop)
    return int(starts[np.argmax(e[starts + n] - e[starts])])


# ---------------------------------------------------------------- audio
def zip_prefix(zpath) -> str:
    """Folder prefix of the members (the real zip has 'MeerKAT_10s_2024-06-12/', test zips have none)."""
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if LBL_DIR in n:
                return n[: n.index(LBL_DIR)]
    raise FileNotFoundError(f"no {LBL_DIR} members in {zpath}")


def _wav_member(src: str, prefix: str = "") -> str:
    return f"{prefix}wav/08000Hz/{src}.wav"


def _cut(args):
    zpath, prefix, audio_dir, jobs, overwrite = args
    out_rows = []
    with zipfile.ZipFile(zpath) as z:
        for src, items in jobs:
            raw = z.read(_wav_member(src, prefix))
            info = sf.info(io.BytesIO(raw))
            x, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            subtype = "PCM_24" if info.subtype == "PCM_24" else "PCM_16"
            for it in items:
                if it["w0"] is None:  # unlabelled: pick window here
                    a = _best_window(x, sr, UNLABELLED_S)
                    b = min(len(x), a + int(round(UNLABELLED_S * sr)))
                    clip_id = f"u_{src}_{int(round(a / sr * 1000)):05d}"
                else:
                    a, b = int(round(it["w0"] * sr)), int(round(it["w1"] * sr))
                    clip_id = f"{src}_{int(round(it['t0'] * 1000)):05d}_{it['lbl']}"
                out = Path(audio_dir) / f"{clip_id}.wav"
                if overwrite or not out.exists():
                    write_wav(out, x[a:b], sr, subtype=subtype)
                out_rows.append(dict(it, clip_id=clip_id, audio_path=str(out.resolve()), sample_rate=int(sr),
                                     duration_s=(b - a) / sr, win_t0=a / sr, win_t1=b / sr, source_subtype=info.subtype))
    return out_rows


def _extract(zpath, audio_dir, items: list[dict], workers: int, overwrite: bool) -> pd.DataFrame:
    by_src: dict[str, list] = {}
    for it in items:
        by_src.setdefault(it["src"], []).append(it)
    jobs = sorted(by_src.items())
    prefix = zip_prefix(zpath)
    chunks = [(str(zpath), prefix, str(audio_dir), jobs[i:i + 100], overwrite) for i in range(0, len(jobs), 100)]
    rows = []
    with mp.get_context("spawn").Pool(max(1, min(workers, len(chunks)))) as p:
        for r in p.imap_unordered(_cut, chunks):
            rows += r
    return pd.DataFrame(rows)


def build(zpath: Path = ZIP, audio_dir: Path = AUDIO_CACHE / NAME, index_dir: Path = INDEX_DIR,
          per_class: int = PER_CLASS, n_unlabelled: int = N_UNLABELLED, workers: int = 12,
          overwrite: bool = False, seed: int = SEED) -> pd.DataFrame:
    audio_dir = make_dir(audio_dir)
    ev, cl = build_index(zpath, index_dir, workers)
    print(f"  index: {len(cl)} clips, {len(ev)} events", flush=True)
    seg = select_segments(ev, seed, per_class)
    lab_items = [dict(src=r.src, lbl=r.lbl, lbl_cat=int(r.lbl_cat), foc=int(r.foc), t0=float(r.t0), t1=float(r.t1),
                      w0=float(r.w0), w1=float(r.w1)) for r in seg.itertuples()]
    empty = cl[cl.n_events == 0].src.sort_values()
    unl = empty.sample(n=min(n_unlabelled, len(empty)), random_state=seed)
    unl_items = [dict(src=s, lbl="", lbl_cat=-1, foc=-1, t0=np.nan, t1=np.nan, w0=None, w1=None) for s in unl]
    df = _extract(zpath, audio_dir, lab_items + unl_items, workers, overwrite)
    zip_prefix_ = zip_prefix(zpath)
    labelled = df.lbl != ""
    out = pd.DataFrame(dict(
        clip_id=df.clip_id, dataset=NAME, audio_path=df.audio_path, sample_rate=df.sample_rate,
        duration_s=df.duration_s, source=Path(zpath).name + ":" + df.src.map(lambda s: _wav_member(s, zip_prefix_)),
        species=np.where(labelled, "meerkat", ""), call_type=df.lbl, caller_id="",
        source_clip=df.src, focal=df.foc, lbl_cat=df.lbl_cat, event_t0=df.t0, event_t1=df.t1,
        win_t0=df.win_t0, win_t1=df.win_t1, source_subtype=df.source_subtype,
    ))
    out["split"] = "unlabelled"
    lab = out.index[labelled]
    out.loc[lab, "split"] = grouped_stratified_split(out.loc[lab, "call_type"], out.loc[lab, "source_clip"], seed=seed).to_numpy()
    return out.sort_values(["split", "clip_id"]).reset_index(drop=True)
