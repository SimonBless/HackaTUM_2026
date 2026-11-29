# Egyptian fruit bat vocalisations (Prat et al. 2017) — summary
See summary.json for all numbers. M = measured on all data. S = sample.

## Integrity (M)
- 30/30 zips are readable (LZMA, method 14).
- 293,238 WAVs, which equals the FileInfo row count. 0 missing.
- 106 GB compressed, 272.8 GB uncompressed.

## Audio
- Format (S, n=2000): 250 kHz, mono, 16-bit PCM, 994-byte header.
- File length (M, from zip member sizes): median 1.41 s, p5 1.28 s, p95 3.71 s, max 47.8 s.
  - All files: 151.4 h.
  - Annotated files (87,986): 48.8 h.
- Voiced time (M, from FileInfo segments):
  - All files: 26.3 h.
  - Annotated files: 9.28 h.
  - Per segment (syllable): median 86 ms, max 1.27 s.
  - Segments per file range from 1 to 163; 43% of files have exactly 1.

## Annotations (M)
- 91,080 rows, 87,986 FileIDs. 82,266 rows cover the whole file, so labels are bout/file-level.
- Context rows: 0 Unknown 640, 1 Separation 504, 2 Biting 1788, 3 Feeding 6683, 4 Fighting 7963, 5 Grooming 383, 6 Isolation 5714, 7 Kissing 362, 8 Landing 16, 9 Mating protest 2338, 10 Threat-like 1065, 11 General 29627, 12 Sleeping 33997.
- 12 contexts have ≥100 files; 8 have ≥1000.
- Emitter:
  - 39,147 positive (41 bats)
  - 44,075 negative (pair known, role uncertain)
  - 7,858 unknown (0)
- Addressee: 32,442 positive (33 bats), 39,368 negative, 19,270 zero.
- Pre/post action codes: about 89% of rows are Present→Stay.

## Spectral energy (S, n=300 voiced annotation sections)
- Median fraction of power above 4 / 8 / 16 / 24 kHz: 0.9996 / 0.91 / 0.12 / 0.011.
- Peak at 11.6 kHz.
- Resampling to 16 kHz loses about 90% of call energy; 32 kHz keeps about 88%.
