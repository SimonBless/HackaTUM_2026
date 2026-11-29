# 2026-11-28 wham-verify

Parity check and timing of the WhAM audio encoder (`src/hackatum/encoders/audio/wham.py`, env `hk-wham`) before it
is used for embedding jobs. Nothing was written to the embedding store.

- **Command**: `sbatch verify.sbatch` from this folder (= `pipeline/preprocessing/scripts/verify_wham.py --n 8`), and
  the same script by hand on the workstation.
- **Jobs**: atcremers 2055432 (node15, A40, 2 CPUs, about 3 min, COMPLETED) -> `report_node15_NVIDIA_A40.json`;
  2055426 was the same check one code step earlier (the 1x1 projection still ran batched; superseded).
  Workstation atcremers120 (RTX 4500 Ada, shared with another job at the time, so its timings are a lower bound) ->
  `report_atcremers120_rtx4500ada_shared.json`.
- **Code**: worktree at d39f92d plus the uncommitted WhAM files; WhAM code 00a8b787c0, weights Zenodo 17633708.
- **Audio**: 8 codas from `datasets/dswp` (44.1 / 48 / 120 kHz) and 8 barks from `datasets/dogspeak` (16 kHz).
- **Status**: COMPLETED, all checks pass on both GPUs.

| Check | Result (A40) |
|---|---|
| key k+1 vs the authors' `vampnet_embed(layer=k)`, time-mean, same 44.1 kHz audio | relative error 0.0, all 20 layers, 16 clips |
| key 10 vs the authors' layer 10 (the wrong pairing) | relative error >= 0.19 |
| batches of 16 vs one clip per call, key 11 | median 5e-7, max 5e-6 |
| authors' 16 kHz route (julius) vs soxr 16 -> 44.1 kHz, key 11 | cosine 0.977 to 0.9997 |
| authors' 16 kHz route vs native-rate audio, DSWP, key 11 | cosine 0.58 to 0.76 (one 120 kHz file: 0.99) |
| 27.3 s clip vs weighted mean of its chunks | 4e-8; cosine 0.989 to the unchunked recipe |
| empty, one sample, 0.1 s, silence | finite |

| Timing (A40, default limits: 16 chunks and 2400 tokens per pass) | clips/s | audio s per s |
|---|---:|---:|
| 1 s clips | 52 | 52 |
| 5 s clips | 23 | 117 |
| 10 s clips | 10.8 | 108 |
| 120 s clips (12 chunks each) | 0.90 | 108 |
| DSWP codas as they are (1.2 to 2.5 s, all lengths differ) | 22.7 | 36 |

Peak GPU memory: 2.5 GB allocated, 6.6 GB reserved by PyTorch over the whole run. On the shared RTX 4500 Ada: 50,
10.3, 4.7 and 0.39 clips/s for 1 s, 5 s, 10 s and 120 s clips, 15.9 for the DSWP codas.
