# GeoWarP on audio: clotho_textctrl

Generated 2026-11-29T01:59:15+00:00 by `pipeline/alignment/scripts/rosetta_audio.py report` from `results.jsonl` (mean ± std over seeds).

Training corpus 4884 items (two disjoint halves of 2442), validation 1045 paired items. Zero-shot sets: . Audio X: `mpnet_captions`.

Reference levels: FOSCTTM chance 0.5.

## Geometry (paired validation set, centred)

Paper scores on the clip pairs; the last two columns are our extra diagnostic on the class means (uses labels).

| X | Y | n | CKA | mutual k-NN | TSI | QSI | class-mean CKA | class-mean mutual k-NN |
|---|---|---|---|---|---|---|---|---|
| mpnet_captions | qwen3_emb_8b_paper__captions | 1045 | 0.938 | 0.696 | 0.839 | 0.831 | nan | nan (k=None) |

## Unpaired (Sec. 4.1)

| method | X | Y | pairs | seeds | FOSCTTM ↓ | mean rank ↓ | label transfer % |
|---|---|---|---|---|---|---|---|
| mini-vec2vec | mpnet_captions | qwen3_emb_8b_paper__captions | 0 | 5 | 0.000 ± 0.000 | 1.449 ± 0.506 | – |
| ours | mpnet_captions | qwen3_emb_8b_paper__captions | 0 | 5 | 0.000 ± 0.000 | 1.302 ± 0.066 | – |

## Supervised reference (all training pairs)

| method | X | Y | pairs | seeds | FOSCTTM ↓ | mean rank ↓ | label transfer % |
|---|---|---|---|---|---|---|---|
| orthogonal | mpnet_captions | qwen3_emb_8b_paper__captions | 4884 | 5 | 0.000 ± 0.000 | 1.000 ± 0.000 | – |

## Geometry vs alignment (Sec. 4.3)

Needs at least 3 encoder pairs with results; have 1.
