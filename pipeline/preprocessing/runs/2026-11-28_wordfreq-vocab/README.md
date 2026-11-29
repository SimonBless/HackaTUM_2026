# 2026-11-28 wordfreq-vocab

Per-word text embeddings of a general English vocabulary (not vision-specific), for the pivot.

- **Vocabulary** `wordfreq_en50k`: the 50,000 most frequent English words from wordfreq 3.1.1
  (`top_n_list('en', wordlist='large')`: Wikipedia, subtitles, news, books, web, Twitter, Reddit), keeping only
  lowercase a-z tokens (drops numbers, contractions, punctuation; 52,194 candidates scanned). Rows are sorted by
  frequency (`rank` 1 = "the", `zipf` 7.73 … 2.51), so any top-N cut is a row prefix. Names and some web/slang
  tokens are included; wordfreq does not tag them.
- **Encoders**: qwen3-emb-0.6b, qwen3-emb-4b, qwen3-emb-8b (int8), clap_htsat_unfused, larger_clap_general,
  clap2_xs, clap2_small, clap2_large, biolingual. Prompt: `word` (the bare word) only.
- **Command**: `sbatch --time=01:20:00 -o <run>/logs/%x_%j.log -e <run>/logs/%x_%j.log
  pipeline/preprocessing/scripts/embed_vocab.sbatch --vocab wordfreq_en50k` (Slurm job 2055190, atcremers; 2055169 was cancelled while pending).
- **Output**: `~/embeddings/vocab/wordfreq_en50k/` (`words.parquet`: row, word, rank, zipf;
  `vocab.json`; `word/<encoder>.npy` float32 [50000, d] L2-normalised + `word/<encoder>.json`).
- **Read / cut**:
  ```python
  from hackatum import vocab
  words = vocab.words("wordfreq_en50k", top=10_000)
  X, meta = vocab.load("wordfreq_en50k", "qwen3-emb-4b", top=10_000)   # or min_zipf=4.0 (~7k words)
  ```
- **Status**: COMPLETED 2026-11-28 (~25 min on one GPU); 9 encoders, 50,000 rows each, finite and L2-normalised; 2.1 GB.
- **Note**: on bare words the CLAP2 text towers return look-alike spellings as neighbours ("tiger" → "tired", "tide"); the Qwen3 models return related meanings ("tigers", "lion", "leopard").
