import importlib.util
import re
from pathlib import Path

import pandas as pd

from hackatum import viewer
from hackatum.fake_data import make_fake

REPO = Path(__file__).resolve().parents[1]


def _fake(tmp_path):
    work, results = tmp_path / "work", tmp_path / "results"
    rid = make_fake(work, results, n_clips=24, n_unlabelled=4)
    return work, results, rid


def test_run_page_has_audio_and_top3(tmp_path):
    work, results, rid = _fake(tmp_path)
    r = viewer.load_result(rid, results)
    page = viewer.render_run(r, results_dir=results, work=work, n=12)
    assert page.count("<audio") == 12
    assert page.count("data:audio/wav;base64,") == 12
    pc = pd.read_parquet(results / "per_clip" / f"{rid}.parquet").set_index("clip_id")
    texts = pd.read_parquet(work / "emb/text/fake_birds/faketext/desc_v1/texts.parquet")
    text_of = dict(zip(texts["text_id"], texts["text"]))
    shown = re.findall(r"<code>(fake_birds_\d+)</code>", page)
    assert len(shown) == 12
    for cid in shown:
        for tid in list(pc.loc[cid, "text_ids"])[:3]:
            assert text_of[tid] in page
    assert page.count('<ol class="top">') == 12
    assert "used only for scoring" in page
    assert "<svg" in page and "shuffled text" in page and "random rotation" in page
    assert "unlabelled clip" in page  # unlabelled clips are picked too


def test_wide_per_clip_layout():
    df = pd.DataFrame({"clip_id": ["a"], "text_id_1": ["x"], "score_1": [0.9], "text_id_2": ["y"], "score_2": [0.5]})
    out = viewer.normalize_per_clip(df)
    assert out.loc[0, "text_ids"] == ["x", "y"] and out.loc[0, "scores"] == [0.9, 0.5]


def test_missing_mapped_and_audio_degrades(tmp_path):
    work, results, rid = _fake(tmp_path)
    r = viewer.load_result(rid, results)
    r.pop("mapped")
    for p in (work / "audio_cache").rglob("*.wav"):
        p.unlink()
    page = viewer.render_run(r, results_dir=results, work=work, n=10)
    assert "audio not available" in page and "No embeddings available" in page


def test_caveats_flag_non_unpaired_runs():
    assert any("Oracle" in c for c in viewer.caveats({"method": "centroid_qap"}))
    assert any("pairs" in c for c in viewer.caveats({"method": "procrustes_few_pair"}))
    assert any("in-domain" in c for c in viewer.caveats({"audio_encoder": "animal2vec", "dataset": "meerkat"}))
    assert viewer.caveats({"method": "geowarp", "audio_encoder": "beats", "text_encoder": "qwen3"}) == []


def test_index_and_cli(tmp_path):
    work, results, rid = _fake(tmp_path)
    make_fake(work, results, n_clips=12, audio_encoder="otherenc", method="random_rotation", acc=0.2)
    spec = importlib.util.spec_from_file_location("make_viewer", REPO / "scripts" / "make_viewer.py")
    mv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mv)
    mv.main(["--all", "--pages", "--results", str(results), "--work", str(work), "--n", "10"])
    idx = (results / "viewer" / "index.html").read_text()
    assert "fakeenc" in idx and "otherenc" in idx and f"{rid}.html" in idx
    assert (results / "viewer" / f"{rid}.html").stat().st_size < 3_000_000
