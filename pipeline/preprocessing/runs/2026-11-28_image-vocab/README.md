# 2026-11-28 image-vocab

Per-word text embeddings of an image-class vocabulary, for the pivot away from animal-sound labels.

- **Vocabulary** `imagenet1k`: OpenAI CLIP's cleaned ImageNet-1k class names (`open_clip.zero_shot_metadata`),
  998 unique words (duplicates "missile", "sunglasses" merged; `source_ids` keeps the class indices).
- **Encoders** (all text encoders with weights on atcremers): qwen3-emb-0.6b, qwen3-emb-4b, qwen3-emb-8b (int8),
  clap_htsat_unfused, larger_clap_general, clap2_xs, clap2_small, clap2_large, biolingual. The LLMs of
  `hf_llm.py` (Qwen3-8B/32B, Gemma-3-27B, LLaMA-13B) are only staged on LRZ DSS, so they are not included.
- **Prompts**: `word` (bare word) and `photo` ("a photo of a {word}.").
- **Command**: `sbatch pipeline/preprocessing/scripts/embed_vocab.sbatch` (Slurm job 2055109, atcremers).
- **Output**: `$HK_WORK/vocab/imagenet1k/` = `~/embeddings/vocab/imagenet1k/`
  (`words.parquet`, `vocab.json`, `<prompt>/<encoder>.npy` float32 L2-normalised + `<encoder>.json`).
- **Read**: `from hackatum import vocab; X, meta = vocab.load("imagenet1k", "larger_clap_general")`.
- **Status**: COMPLETED 2026-11-28 (~3 min on one GPU); 9 encoders × 2 prompts, 998 rows each, all L2-normalised; 84 MB.
