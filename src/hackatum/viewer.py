"""Self-contained static HTML viewer for alignment runs (no server, no external JS/CSS).

Inputs (all optional except the results JSON):
- results JSON (`hackatum.results`), incl. `metrics`, `baselines`, `per_clip`.
- per-clip parquet `RESULTS/per_clip/<run_id>.parquet`: `clip_id` plus the top-k texts in one of these layouts
    * list columns `text_ids` + `scores` (preferred; also `top_text_ids`/`top_scores`, `topk_text_ids`/`topk_scores`)
    * wide columns `text_id_1..k` + `score_1..k` (or `top1_text_id`/`top1_score`, ...)
- manifest `WORK/manifests/<dataset>.parquet` (audio paths, labels, split).
- text cache `texts.parquet` (text_id -> text, label) for the run's text encoder / text set.
- for the scatter: `result["mapped"]` -> npz with `audio`, `audio_ids`, `text`, `text_ids` (points in the shared
  space after alignment). Without it the viewer falls back to a PCA of the cached (unmapped) audio embeddings.

Labels are only *displayed* (and marked as used only for scoring); nothing here feeds back into alignment.
"""

from __future__ import annotations

import base64
import html
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from hackatum import cache, paths
from hackatum.manifest import LABEL_LEVELS

esc = html.escape
GATE_P = 0.05

# ------------------------------------------------------------------------------------------------ data loading


def _rel(p: Path, base: Path) -> Path:
    return Path(p).relative_to(base)


def load_result(run_id: str, results_dir: Path) -> dict:
    p = Path(results_dir) / f"{run_id}.json"
    if not p.exists():
        cands = sorted(Path(results_dir).glob(f"*{run_id}*.json"))
        if len(cands) != 1:
            raise FileNotFoundError(f"no unique results JSON for {run_id!r} in {results_dir} ({len(cands)} matches)")
        p = cands[0]
    return json.loads(p.read_text())


def load_all_results(results_dir: Path) -> list[dict]:
    out = []
    for p in sorted(Path(results_dir).glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and "run_id" in r:
            out.append(r)
    return out


def normalize_per_clip(df: pd.DataFrame) -> pd.DataFrame:
    """Return columns clip_id, text_ids (list), scores (list) from any supported per-clip layout."""
    for ids_col, sc_col in (("text_ids", "scores"), ("top_text_ids", "top_scores"), ("topk_text_ids", "topk_scores")):
        if ids_col in df.columns:
            sc = df[sc_col] if sc_col in df.columns else [[np.nan] * len(x) for x in df[ids_col]]
            return pd.DataFrame({"clip_id": df["clip_id"].astype(str),
                                 "text_ids": [list(map(str, x)) for x in df[ids_col]],
                                 "scores": [list(map(float, x)) for x in sc]})
    pats = [(r"^text_id_(\d+)$", "score_{}"), (r"^top(\d+)_text_id$", "top{}_score"),
            (r"^top_(\d+)_text_id$", "top_{}_score"), (r"^text_id(\d+)$", "score{}")]
    for pat, score_fmt in pats:
        ks = sorted(int(m.group(1)) for c in df.columns if (m := re.match(pat, c)))
        if ks:
            id_cols = [next(c for c in df.columns if re.match(pat, c) and int(re.match(pat, c).group(1)) == k)
                       for k in ks]
            sc_cols = [score_fmt.format(k) for k in ks]
            ids = df[id_cols].astype(str).values.tolist()
            scores = [[float(row[c]) if c in df.columns else np.nan for c in sc_cols]
                      for _, row in df.iterrows()]
            return pd.DataFrame({"clip_id": df["clip_id"].astype(str), "text_ids": ids, "scores": scores})
    raise ValueError(f"unrecognised per-clip layout, columns: {list(df.columns)}")


def _load_texts(work: Path, r: dict) -> pd.DataFrame | None:
    try:
        d = work / _rel(cache.text_dir(r["dataset"], r["text_encoder"], r["text_set"]), paths.WORK)
    except (KeyError, ValueError):
        return None
    p = d / "texts.parquet"
    return pd.read_parquet(p) if p.exists() else None


def _load_manifest(work: Path, dataset: str) -> pd.DataFrame | None:
    p = work / _rel(paths.MANIFESTS, paths.WORK) / f"{dataset}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    for c in LABEL_LEVELS:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
    df["clip_id"] = df["clip_id"].astype(str)
    return df


# ------------------------------------------------------------------------------------------------ audio


def _resample(x: np.ndarray, sr: int, sr_out: int) -> np.ndarray:
    """Band-limited FFT resampling (downsampling only), numpy only."""
    if sr <= sr_out or x.size == 0:
        return x
    n_out = max(1, int(round(x.size * sr_out / sr)))
    X = np.fft.rfft(x)
    return np.fft.irfft(X[: n_out // 2 + 1], n_out) * (n_out / x.size)


def audio_data_uri(path: str, sr_out: int = 16000, max_s: float = 5.0) -> str | None:
    """Read a WAV, mix to mono, crop, downsample, peak-normalise, return a base64 data URI (16-bit PCM)."""
    import soundfile as sf

    try:
        info = sf.info(path)
        x, sr = sf.read(path, frames=int(max_s * info.samplerate), dtype="float32", always_2d=True)
    except Exception:  # missing / unreadable file: the card says so instead of crashing the whole page
        return None
    x = x.mean(axis=1)
    x = _resample(x, sr, sr_out)
    sr = min(sr, sr_out)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0:
        x = 0.9 * x / peak
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ------------------------------------------------------------------------------------------------ helpers


def primary_level(r: dict, man: pd.DataFrame | None) -> str | None:
    for lv in (r.get("metrics") or {}):
        if lv in LABEL_LEVELS:
            return lv
    if man is not None:
        for lv in LABEL_LEVELS:
            if lv in man.columns and (man[lv] != "").any():
                return lv
    return None


def _baseline_acc(b, level):
    if not isinstance(b, dict):
        return None
    if isinstance(b.get(level), dict):
        return b[level].get("acc")
    if "acc" in b and not any(isinstance(v, dict) for v in b.values()):
        return b.get("acc")
    return None


def gate(m: dict) -> bool | None:
    acc, ch, p = m.get("acc"), m.get("chance"), m.get("p_value")
    if acc is None or ch is None:
        return None
    return bool(acc > ch and (p is None or p < GATE_P)) if p is not None else None


def caveats(r: dict) -> list[str]:
    """Honest per-run flags about what is (not) unpaired."""
    a = str(r.get("audio_encoder", "")).lower()
    t = str(r.get("text_encoder", "")).lower()
    m = str(r.get("method", "")).lower()
    ds = str(r.get("dataset", "")).lower()
    out = []
    if "centroid" in m or "qap" in m:
        out.append("Oracle panel: class centroids are formed with labels, so this is <b>not</b> label-free.")
    if "procrustes" in m and "wasserstein" not in m:
        out.append("Reference: Procrustes on audio-text <b>pairs</b> (few or all) - not unpaired.")
    if "clap" in a or "biolingual" in a or "clap" in t:
        out.append("CLAP/BioLingual towers were trained on audio-text pairs - a text-trained reference, not the "
                   "unpaired claim.")
    if ("a2v" in a or "animal2vec" in a) and "meerkat" in ds:
        out.append("animal2vec was pretrained on MeerKAT audio (in-domain, label-free).")
    return out


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else esc(str(x))


def select_clips(pc: pd.DataFrame, man: pd.DataFrame | None, level: str | None, n: int, seed: int = 0,
                 split: str | None = None) -> pd.DataFrame:
    """Pick n clips, spread across (split, label) groups, deterministically."""
    df = pc.copy()
    if man is not None:
        df = df.merge(man, on="clip_id", how="left")
    if split and "split" in df.columns:
        df = df[df["split"] == split]
    rng = np.random.default_rng(seed)
    key = [c for c in ("split", level) if c and c in df.columns]
    groups = [g.iloc[rng.permutation(len(g))] for _, g in df.groupby(key, sort=True)] if key else \
        [df.iloc[rng.permutation(len(df))]]
    picked, i = [], 0
    while len(picked) < min(n, len(df)):
        for g in groups:
            if i < len(g) and len(picked) < n:
                picked.append(g.iloc[i])
        i += 1
    return pd.DataFrame(picked).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ scatter

N_COLORS = 8


def _pca2(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:2].T


def _color_map(labels: list[str]) -> dict[str, int]:
    counts = pd.Series([lab for lab in labels if lab]).value_counts()
    keep = list(counts.index[:N_COLORS])
    return {lab: i for i, lab in enumerate(sorted(keep))}


def scatter_svg(a_xy, a_lab, t_xy=None, t_lab=None, t_text=None, highlight=None, a_ids=None, legend_title=""):
    """Inline SVG scatter. Colours are CSS classes (.c0..c7, .cx other, .cu unlabelled) so dark mode works."""
    pts = a_xy if t_xy is None else np.vstack([a_xy, t_xy])
    lo, hi = pts.min(0), pts.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1)
    W, H, pad = 640, 420, 22

    def tr(p):
        return pad + (p[:, 0] - lo[0]) / span[0] * (W - 2 * pad), H - pad - (p[:, 1] - lo[1]) / span[1] * (H - 2 * pad)

    cmap = _color_map(list(a_lab) + list(t_lab if t_lab is not None else []))

    def cls(lab):
        return "cu" if not lab else (f"c{cmap[lab]}" if lab in cmap else "cx")

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="PCA scatter of audio and text points" '
           f'class="scatter">', f'<rect x="0" y="0" width="{W}" height="{H}" class="plotbg"/>']
    ax, ay = tr(a_xy)
    hl = highlight or {}
    for i in range(len(a_xy)):
        tip = esc(f"{a_ids[i] if a_ids is not None else i}: {a_lab[i] or 'unlabelled'}")
        out.append(f'<circle cx="{ax[i]:.1f}" cy="{ay[i]:.1f}" r="3.6" class="pt {cls(a_lab[i])}">'
                   f'<title>{tip}</title></circle>')
    if t_xy is not None:
        tx, ty = tr(t_xy)
        for j in range(len(t_xy)):
            s = 6
            tip = esc(f"text: {t_text[j] if t_text is not None else ''} [{t_lab[j]}]")
            out.append(f'<rect x="{tx[j] - s / 2:.1f}" y="{ty[j] - s / 2:.1f}" width="{s}" height="{s}" '
                       f'transform="rotate(45 {tx[j]:.1f} {ty[j]:.1f})" class="tp {cls(t_lab[j])}">'
                       f'<title>{tip}</title></rect>')
    if a_ids is not None:
        idx = {cid: i for i, cid in enumerate(a_ids)}
        for cid, num in hl.items():
            if cid in idx:
                i = idx[cid]
                out.append(f'<circle cx="{ax[i]:.1f}" cy="{ay[i]:.1f}" r="7" class="ring"/>'
                           f'<text x="{ax[i] + 8:.1f}" y="{ay[i] - 6:.1f}" class="lbl">{num}</text>')
    out.append("</svg>")
    leg = [f'<span class="lg"><i class="sw c{v}"></i>{esc(k)}</span>' for k, v in sorted(cmap.items(), key=lambda kv: kv[1])]
    if any(lab and lab not in cmap for lab in list(a_lab) + list(t_lab if t_lab is not None else [])):
        leg.append('<span class="lg"><i class="sw cx"></i>other</span>')
    if any(not lab for lab in a_lab):
        leg.append('<span class="lg"><i class="sw cu"></i>unlabelled</span>')
    shapes = '<span class="lg"><i class="sh dot"></i>audio clip</span>'
    if t_xy is not None:
        shapes += '<span class="lg"><i class="sh dia"></i>text description</span>'
    return "".join(out), f'<div class="legend">{shapes}<span class="lgt">{esc(legend_title)}</span>{"".join(leg)}</div>'


def build_scatter(r: dict, results_dir: Path, work: Path, man, texts, level, shown_ids, max_points=1500, seed=0):
    lab_of = dict(zip(man["clip_id"], man[level])) if man is not None and level else {}
    tlab_of = dict(zip(texts["text_id"].astype(str), texts["label"].astype(str))) if texts is not None else {}
    ttext_of = dict(zip(texts["text_id"].astype(str), texts["text"].astype(str))) if texts is not None else {}
    note, a, aid, t, tid = "", None, None, None, None
    mp = r.get("mapped")
    if mp and (Path(results_dir) / mp).exists():
        z = np.load(Path(results_dir) / mp, allow_pickle=False)
        a, aid = z["audio"].astype(np.float32), [str(s) for s in z["audio_ids"]]
        if "text" in z.files:
            t, tid = z["text"].astype(np.float32), [str(s) for s in z["text_ids"]]
        note = "PCA of the shared space after alignment: audio clips (dots) and text descriptions (diamonds)."
    else:
        try:
            d = work / _rel(cache.audio_dir(r["dataset"], r["audio_encoder"], r.get("audio_variant", "resample")),
                            paths.WORK)
            info = json.loads((d / "info.json").read_text())
            k = r.get("layer") if r.get("layer") is not None else info["last_layer"]
            a = np.load(d / f"layer_{k}.npy").astype(np.float32)
            aid = (d / "ids.txt").read_text().split()
            note = ("No mapped points saved for this run (results JSON key <code>mapped</code>); showing a PCA of the "
                    "<b>unmapped</b> audio embeddings only.")
        except (KeyError, FileNotFoundError, ValueError, OSError):
            return None
    if len(aid) > max_points:
        keep = set(shown_ids)
        rng = np.random.default_rng(seed)
        order = [i for i in rng.permutation(len(aid)) if aid[i] not in keep]
        sel = sorted([i for i, c in enumerate(aid) if c in keep] + order[: max_points - len(keep)])
        a, aid = a[sel], [aid[i] for i in sel]
    a_lab = [lab_of.get(c, "") for c in aid]
    if any(a_lab):
        legend_title = f"colour = true {level} (used only for scoring)"
    else:
        legend_title = "colour = text label of each point (no audio labels)"
    if t is not None:
        xy = _pca2(np.vstack([a, t]))
        a_xy, t_xy = xy[: len(a)], xy[len(a):]
        t_lab = [tlab_of.get(s, "") for s in tid]
        t_text = [ttext_of.get(s, s) for s in tid]
    else:
        a_xy, t_xy, t_lab, t_text = _pca2(a), None, None, None
    hl = {cid: i + 1 for i, cid in enumerate(shown_ids)}
    svg, legend = scatter_svg(a_xy, a_lab, t_xy, t_lab, t_text, hl, aid, legend_title)
    return svg, legend, note


# ------------------------------------------------------------------------------------------------ HTML

CSS = """
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1f23;--mute:#5d636d;--line:#e3e3df;--acc:#2b59c3;--accbg:#e8eefb;
--ok:#1f7a4d;--okbg:#e2f3ea;--bad:#a23b2a;--badbg:#f8e6e2;--warn:#7a5b00;--warnbg:#fbf2d5;--bar:#2b59c3;--bar2:#9aa3b2;
--c0:#2b6cb0;--c1:#d9822b;--c2:#2f9e6e;--c3:#c2413b;--c4:#8a5cc2;--c5:#8c6a3f;--c6:#d45d9e;--c7:#5f8f1c;--cx:#7d8590;--cu:#b9bec6}
@media (prefers-color-scheme:dark){:root{--bg:#14161a;--card:#1d2026;--ink:#e7e9ee;--mute:#a0a7b3;--line:#2e333b;
--acc:#8fb0ff;--accbg:#1f2a44;--ok:#6fd3a0;--okbg:#17352a;--bad:#ff9b8a;--badbg:#3d201b;--warn:#f0cf6b;--warnbg:#3a3117;
--bar:#8fb0ff;--bar2:#5f6775;--c0:#6ea8ff;--c1:#f2a65a;--c2:#5fd3a0;--c3:#ff7b72;--c4:#bb9af7;--c5:#c9a06b;--c6:#f48fc6;
--c7:#a6d65a;--cx:#8b929c;--cu:#4a505a}}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.55rem;line-height:1.25;margin:0 0 4px}h2{font-size:1.15rem;margin:36px 0 12px}
.mute{color:var(--mute)}code{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;word-break:break-all}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}.chip{background:var(--card);border:1px solid var(--line);
border-radius:999px;padding:2px 10px;font-size:13px}.chip b{font-weight:600}
.note{border-radius:10px;padding:10px 14px;margin:10px 0;font-size:14px;background:var(--warnbg);color:var(--ink);
border-left:4px solid var(--warn)}.note.info{background:var(--accbg);border-left-color:var(--acc)}
.tbl{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:12px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:8px 12px;text-align:left;
border-bottom:1px solid var(--line);white-space:nowrap}th{font-weight:600;color:var(--mute);font-size:12.5px;
text-transform:uppercase;letter-spacing:.03em}tr:last-child td{border-bottom:0}td.num{text-align:right;
font-variant-numeric:tabular-nums}
.badge{display:inline-block;border-radius:6px;padding:1px 8px;font-size:12.5px;font-weight:600}
.pass{background:var(--okbg);color:var(--ok)}.fail{background:var(--badbg);color:var(--bad)}
.na{background:var(--line);color:var(--mute)}
.bars{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));margin-top:14px}
.barcard{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.brow{display:grid;grid-template-columns:118px 1fr 52px;align-items:center;gap:8px;font-size:13.5px;margin:6px 0}
.track{position:relative;height:12px;background:var(--bg);border-radius:6px;overflow:visible}
.fill{height:100%;border-radius:6px;background:var(--bar)}.fill.b{background:var(--bar2)}
.chance{position:absolute;top:-4px;bottom:-4px;border-left:2px dashed var(--ink);opacity:.55}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fill,minmax(300px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;display:flex;
flex-direction:column;gap:10px;min-width:0}
.ch{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}.idx{font-weight:700;color:var(--acc)}
.split{font-size:12px;border:1px solid var(--line);border-radius:6px;padding:0 6px;color:var(--mute)}
audio{width:100%;height:40px}
ol.top{margin:0;padding:0;list-style:none;display:flex;flex-direction:column;gap:8px}
ol.top li{display:grid;grid-template-columns:22px 1fr;gap:6px}.rk{color:var(--mute);font-weight:600}
.tx{overflow-wrap:anywhere}.sc{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--mute);margin-top:2px}
.sbar{flex:1;height:5px;background:var(--bg);border-radius:3px}.sbar i{display:block;height:100%;border-radius:3px;
background:var(--bar)}
.truth{font-size:13px;border-top:1px dashed var(--line);padding-top:8px;color:var(--mute)}
.truth b{color:var(--ink)}.truth .tag{font-size:11px;text-transform:uppercase;letter-spacing:.04em}
.plot{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px}
svg.scatter{width:100%;max-width:760px;height:auto;display:block;margin:0 auto}.plotbg{fill:var(--card)}
.pt{fill-opacity:.78;stroke:var(--card);stroke-width:.6}.tp{stroke-width:1.8;fill:var(--card)}
.ring{fill:none;stroke:var(--ink);stroke-width:1.4}.lbl{font-size:11px;font-weight:700;fill:var(--ink)}
.c0{fill:var(--c0);stroke:var(--c0);background:var(--c0)}.c1{fill:var(--c1);stroke:var(--c1);background:var(--c1)}
.c2{fill:var(--c2);stroke:var(--c2);background:var(--c2)}.c3{fill:var(--c3);stroke:var(--c3);background:var(--c3)}
.c4{fill:var(--c4);stroke:var(--c4);background:var(--c4)}.c5{fill:var(--c5);stroke:var(--c5);background:var(--c5)}
.c6{fill:var(--c6);stroke:var(--c6);background:var(--c6)}.c7{fill:var(--c7);stroke:var(--c7);background:var(--c7)}
.cx{fill:var(--cx);stroke:var(--cx);background:var(--cx)}.cu{fill:var(--cu);stroke:var(--cu);background:var(--cu)}
.pt.c0,.pt.c1,.pt.c2,.pt.c3,.pt.c4,.pt.c5,.pt.c6,.pt.c7,.pt.cx,.pt.cu{stroke:var(--card)}
.tp.c0,.tp.c1,.tp.c2,.tp.c3,.tp.c4,.tp.c5,.tp.c6,.tp.c7,.tp.cx,.tp.cu{fill:var(--card)}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px;margin-top:8px;align-items:center}
.lg{display:inline-flex;align-items:center;gap:6px}.lgt{color:var(--mute);flex-basis:100%;font-size:12.5px}
.sw{width:11px;height:11px;border-radius:50%;display:inline-block}
.sh{display:inline-block;width:10px;height:10px;border:1.8px solid var(--mute)}.sh.dot{border-radius:50%;
background:var(--mute)}.sh.dia{transform:rotate(45deg);width:8px;height:8px}
.heat td.cell{text-align:center;font-variant-numeric:tabular-nums}
a{color:var(--acc)}footer{margin-top:40px;font-size:13px;color:var(--mute)}
@media (max-width:520px){h1{font-size:1.3rem}.brow{grid-template-columns:96px 1fr 46px}.grid{grid-template-columns:1fr}}
"""


def _page(title: str, body: str) -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="color-scheme" content="light dark"><title>{esc(title)}</title>'
            f"<style>{CSS}</style></head><body><main>{body}</main></body></html>")


def _metrics_section(r: dict) -> str:
    metrics = r.get("metrics") or {}
    bases = r.get("baselines") or {}
    if not metrics:
        return '<p class="mute">No metrics in this results file.</p>'
    rows, bars = [], []
    for lv, m in metrics.items():
        if not isinstance(m, dict):
            continue
        g = gate(m)
        badge = ('<span class="badge na">n/a</span>' if g is None else
                 '<span class="badge pass">above chance, p&lt;0.05</span>' if g else
                 '<span class="badge fail">not significant</span>')
        bvals = {b: _baseline_acc(v, lv) for b, v in bases.items()}
        ratio = m["acc"] / m["chance"] if m.get("acc") is not None and m.get("chance") else None
        rows.append(f"<tr><td>{esc(lv)}</td><td class=num><b>{_fmt(m.get('acc'))}</b></td>"
                    f"<td class=num>{_fmt(m.get('chance'))}</td><td class=num>{_fmt(ratio, 2)}&times;</td>"
                    + "".join(f"<td class=num>{_fmt(bvals[b])}</td>" for b in bases)
                    + f"<td class=num>{_fmt(m.get('p_value'))}</td><td class=num>{_fmt(m.get('n_null'))}</td>"
                    f"<td>{badge}</td></tr>")
        vals = [(str(r.get("method", "method")), m.get("acc"), "")] + [(b.replace("_", " "), v, "b")
                                                                      for b, v in bvals.items()]
        top = max([v for _, v, _ in vals if v is not None] + [m.get("chance") or 0, 1e-9])
        scale = min(1.0, top * 1.15) or 1.0
        ch = m.get("chance")
        chance_html = (f'<span class="chance" style="left:{100 * ch / scale:.1f}%" title="chance {ch:.3f}"></span>'
                       if ch is not None else "")
        brs = "".join(
            f'<div class="brow"><span>{esc(name)}</span><span class="track">'
            f'<span class="fill {c}" style="width:{100 * (v or 0) / scale:.1f}%;display:block"></span>{chance_html}'
            f'</span><span class="num">{_fmt(v, 2)}</span></div>' for name, v, c in vals)
        bars.append(f'<div class="barcard"><b>{esc(lv)}</b> <span class="mute">accuracy; dashed line = chance'
                    f'</span>{brs}</div>')
    head = ("<tr><th>level</th><th>acc</th><th>chance</th><th>over chance</th>"
            + "".join(f"<th>{esc(b.replace('_', ' '))}</th>" for b in bases)
            + "<th>p</th><th>nulls</th><th>gate (this run)</th></tr>")
    return (f'<div class="tbl"><table>{head}{"".join(rows)}</table></div><div class="bars">{"".join(bars)}</div>'
            f'<p class="mute" style="font-size:13px">Gate (decision 7): above chance and p&lt;{GATE_P} against the '
            f"null runs, <i>consistent over &ge;3 seeds</i> - check the index page for the other seeds.</p>")


def _card(k: int, row, texts_of: dict, tlabel_of: dict, level: str | None, audio_uri: str | None) -> str:
    ids, scores = list(row["text_ids"])[:3], list(row["scores"])[:3]
    smax = max([abs(s) for s in scores if np.isfinite(s)] + [1e-9])
    items = []
    for j, (tid, s) in enumerate(zip(ids, scores)):
        w = 100 * max(0.0, s) / smax if np.isfinite(s) else 0
        items.append(f'<li><span class="rk">{j + 1}</span><div><div class="tx">{esc(texts_of.get(tid, tid))}</div>'
                     f'<div class="sc"><span class="sbar"><i style="width:{w:.0f}%"></i></span>'
                     f'<span>{_fmt(s)}</span></div></div></li>')
    audio = (f'<audio controls preload="none" src="{audio_uri}"></audio>' if audio_uri else
             '<p class="mute">audio not available on this machine</p>')
    labels = [(lv, row.get(lv, "")) for lv in LABEL_LEVELS if isinstance(row.get(lv, ""), str) and row.get(lv, "")]
    if labels:
        truth = " &middot; ".join(f"{esc(lv)}: <b>{esc(v)}</b>" for lv, v in labels)
        match = ""
        true = row.get(level, "") if level else ""
        tl = tlabel_of.get(ids[0]) if ids else None
        if true and tl:
            match = (' &middot; <span class="badge pass">top-1 matches</span>' if tl == true else
                     ' &middot; <span class="badge fail">top-1 differs</span>')
        truth_html = (f'<div class="truth"><span class="tag">true label &middot; used only for scoring</span><br>'
                      f"{truth}{match}</div>")
    else:
        truth_html = '<div class="truth"><span class="tag">no label</span> - unlabelled clip</div>'
    split = row.get("split", "")
    split_html = f'<span class="split">{esc(split)}</span>' if isinstance(split, str) and split else ""
    return (f'<article class="card" id="clip-{k}"><div class="ch"><span class="idx">#{k}</span>'
            f"<code>{esc(str(row['clip_id']))}</code>{split_html}</div>{audio}"
            f'<ol class="top">{"".join(items)}</ol>{truth_html}</article>')


def render_run(r: dict, results_dir: Path | None = None, work: Path | None = None, n: int = 20, seed: int = 0,
               split: str | None = None, sr_out: int = 16000, max_s: float = 5.0) -> str:
    results_dir = Path(results_dir or paths.RESULTS)
    work = Path(work or paths.WORK)
    man = _load_manifest(work, r.get("dataset", ""))
    texts = _load_texts(work, r)
    level = primary_level(r, man)
    texts_of = dict(zip(texts["text_id"].astype(str), texts["text"].astype(str))) if texts is not None else {}
    tlabel_of = dict(zip(texts["text_id"].astype(str), texts["label"].astype(str))) if texts is not None else {}

    cfg_keys = ["dataset", "audio_encoder", "audio_variant", "layer", "text_encoder", "text_set", "method", "seed"]
    chips = "".join(f'<span class="chip">{esc(k.replace("_", " "))}: <b>{esc(str(r[k]))}</b></span>'
                    for k in cfg_keys if r.get(k) is not None)
    params = r.get("params") or {}
    params_html = (f'<p class="mute" style="font-size:13px">params: <code>{esc(json.dumps(params))}</code></p>'
                   if params else "")
    notes = "".join(f'<div class="note">{c}</div>' for c in caveats(r))

    body = [f'<p class="mute" style="margin:0"><a href="index.html">all runs</a></p>',
            f"<h1>What does this animal sound like, in words?</h1>",
            f'<p class="mute" style="margin:0"><code>{esc(r.get("run_id", ""))}</code></p>',
            f'<div class="chips">{chips}</div>{params_html}',
            '<div class="note info"><b>Exploratory.</b> The audio encoder and the text encoder were trained '
            "separately, and the alignment saw <b>zero audio-text pairs</b> for this task. Labels are shown only to "
            "score the result and never fed into the alignment.</div>", notes,
            "<h2>Metrics vs baselines</h2>", _metrics_section(r)]

    pc_path = results_dir / (r.get("per_clip") or f"per_clip/{r.get('run_id')}.parquet")
    shown_ids: list[str] = []
    if pc_path.exists():
        pc = normalize_per_clip(pd.read_parquet(pc_path))
        sel = select_clips(pc, man, level, n, seed, split)
        shown_ids = list(sel["clip_id"])
        cards = []
        for k, row in enumerate(sel.to_dict("records"), 1):
            ap = row.get("audio_path")
            uri = audio_data_uri(ap, sr_out, max_s) if isinstance(ap, str) and ap else None
            cards.append(_card(k, row, texts_of, tlabel_of, level, uri))
        if texts is None:
            body.append('<div class="note">Text cache not found - showing text ids instead of descriptions.</div>')
        body += [f"<h2>Clips and their nearest descriptions <span class=mute>({len(sel)} of {len(pc)})</span></h2>",
                 f'<p class="mute">Audio is mono, cropped to {max_s:g} s, downsampled to &le;{sr_out // 1000} kHz '
                 f"and peak-normalised for the web. Scores are similarities in the aligned space.</p>",
                 f'<div class="grid">{"".join(cards)}</div>']
    else:
        body.append(f'<h2>Clips</h2><p class="mute">No per-clip file found (<code>{esc(str(pc_path))}</code>).</p>')

    sc = build_scatter(r, results_dir, work, man, texts, level, shown_ids, seed=seed)
    body.append("<h2>Cluster view</h2>")
    if sc:
        svg, legend, note = sc
        body.append(f'<div class="plot">{svg}{legend}</div><p class="mute" style="font-size:13px">{note} '
                    f"Numbered rings are the clips shown above.</p>")
    else:
        body.append('<p class="mute">No embeddings available for a scatter.</p>')
    body.append('<footer>Generated by <code>scripts/make_viewer.py</code> - static, self-contained file.</footer>')
    return _page(f"Run {r.get('run_id', '')}", "".join(body))


def _over_chance(r: dict, level: str | None = None):
    ms = r.get("metrics") or {}
    lv = level or next((k for k in ms if isinstance(ms[k], dict)), None)
    m = ms.get(lv) or {}
    if m.get("acc") is None or not m.get("chance"):
        return lv, None, m
    return lv, m["acc"] / m["chance"], m


def render_index(runs: list[dict], view_dir: Path | None = None) -> str:
    rows = []
    levels = sorted({lv for r in runs for lv in (r.get("metrics") or {})})
    runs = sorted(runs, key=lambda r: (str(r.get("dataset")), -(_over_chance(r)[1] or 0)))
    for r in runs:
        rid = str(r.get("run_id", ""))
        page = f"{rid}.html"
        link = (f'<a href="{esc(page)}">open</a>' if view_dir is None or (Path(view_dir) / page).exists()
                else '<span class="mute">-</span>')
        cells = []
        for lv in levels:
            m = (r.get("metrics") or {}).get(lv)
            if not isinstance(m, dict):
                cells.append('<td class=num>-</td><td class=num>-</td>')
                continue
            ratio = m["acc"] / m["chance"] if m.get("acc") is not None and m.get("chance") else None
            g = gate(m)
            badge = "" if g is None else (' <span class="badge pass">p&lt;.05</span>' if g else "")
            shuf = _baseline_acc((r.get("baselines") or {}).get("shuffled_text"), lv)
            cells.append(f"<td class=num>{_fmt(m.get('acc'))} <span class=mute>/ {_fmt(shuf)}</span></td>"
                         f"<td class=num><b>{_fmt(ratio, 2)}&times;</b>{badge}</td>")
        rows.append(f"<tr><td>{esc(str(r.get('dataset', '')))}</td><td>{esc(str(r.get('audio_encoder', '')))}</td>"
                    f"<td>{esc(str(r.get('text_encoder', '')))}</td><td>{esc(str(r.get('method', '')))}</td>"
                    f"<td class=num>{esc(str(r.get('seed', '')))}</td>{''.join(cells)}<td>{link}</td></tr>")
    head = ("<tr><th>dataset</th><th>audio enc.</th><th>text enc.</th><th>method</th><th>seed</th>"
            + "".join(f"<th>{esc(lv)} acc / shuffled</th><th>{esc(lv)} over chance</th>" for lv in levels)
            + "<th>viewer</th></tr>")

    # heatmap-ish pivot: per dataset, audio encoder x (text encoder, method), mean over seeds of acc/chance
    pivots = []
    df = pd.DataFrame([{"dataset": r.get("dataset"), "audio": r.get("audio_encoder"),
                        "col": f"{r.get('text_encoder')} &middot; {r.get('method')}",
                        "x": _over_chance(r)[1], "lv": _over_chance(r)[0]} for r in runs])
    if len(df):
        df = df.dropna(subset=["x"])
    for ds, g in (df.groupby("dataset") if len(df) else []):
        p = g.pivot_table(index="audio", columns="col", values="x", aggfunc=["mean", "count"])
        cols = list(p["mean"].columns)
        vmax = max(float(np.nanmax(p["mean"].to_numpy())), 1.0)
        trs = []
        for a in p.index:
            tds = []
            for c in cols:
                v, cnt = p["mean"].loc[a, c], p["count"].loc[a, c]
                if not np.isfinite(v):
                    tds.append("<td class=cell>-</td>")
                    continue
                alpha = 0.08 + 0.6 * max(0.0, min(1.0, (v - 1) / max(vmax - 1, 1e-9)))
                tds.append(f'<td class=cell style="background:color-mix(in srgb,var(--acc) {alpha * 100:.0f}%,'
                           f'transparent)"><b>{v:.2f}&times;</b> <span class=mute>n={int(cnt)}</span></td>')
            trs.append(f"<tr><td>{esc(str(a))}</td>{''.join(tds)}</tr>")
        lv = g["lv"].iloc[0]
        pivots.append(f"<h2>{esc(str(ds))} <span class=mute>- {esc(str(lv))} accuracy over chance, mean over seeds"
                      f"</span></h2><div class=\"tbl heat\"><table><tr><th>audio encoder</th>"
                      + "".join(f"<th>{c}</th>" for c in cols) + f"</tr>{''.join(trs)}</table></div>")
    body = ("<h1>Unpaired animal-audio &harr; text alignment: all runs</h1>"
            '<div class="note info"><b>Exploratory.</b> Over chance = accuracy / chance level; 1.00&times; is random. '
            "Labels are used only for scoring. Every run is listed, failures included.</div>"
            + "".join(pivots)
            + f'<h2>All runs <span class=mute>({len(runs)})</span></h2><div class="tbl"><table>{head}{"".join(rows)}'
            "</table></div><footer>Generated by <code>scripts/make_viewer.py --all</code>.</footer>")
    return _page("Alignment runs", body)
