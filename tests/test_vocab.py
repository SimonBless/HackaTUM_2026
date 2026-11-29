import json

import numpy as np
import pandas as pd

from hackatum import vocab


def test_top_and_min_zipf_cut_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(vocab, "VOCAB", tmp_path)
    d = tmp_path / "v"
    (d / "word").mkdir(parents=True)
    pd.DataFrame({"row": range(5), "word": list("abcde"), "rank": range(1, 6),
                  "zipf": [7.0, 6.0, 5.0, 4.0, 3.0]}).to_parquet(d / "words.parquet")
    np.save(d / "word" / "enc.npy", np.arange(10, dtype=np.float32).reshape(5, 2))
    (d / "word" / "enc.json").write_text(json.dumps({"encoder": "enc"}))

    assert vocab.encoders("v") == ["enc"]
    assert len(vocab.words("v")) == 5
    assert vocab.words("v", top=2)["word"].tolist() == ["a", "b"]
    x, meta = vocab.load("v", "enc", top=3)
    assert x.shape == (3, 2) and meta["encoder"] == "enc"
    assert vocab.load("v", "enc", min_zipf=4.5)[0].shape == (3, 2)
    assert vocab.load("v", "enc", top=2, min_zipf=4.5)[0].shape == (2, 2)
    assert vocab.load_all("v", top=1)["enc"].tolist() == [[0.0, 1.0]]
