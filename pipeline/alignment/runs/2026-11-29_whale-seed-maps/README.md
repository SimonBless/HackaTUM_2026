# Whale: a collection of re-trainings of the strongest map, a 500-word list, the demo page (2026-11-29)

Asked by a teammate. Code: `scripts/whale_seed_maps.py`, `scripts/whale_preview.py`, `dog_bridge/dashboard/whale-demo.html`.

- **Collection** `HK_WORK/dog_bridge/whale_preview/_maps/res_nce_only/`: `original.npz` (copy of the map the experiment
  saved; seed 0, CPU) and `seed_1.npz` ... `seed_10.npz`, float32 weights, scores in `collection.json`. Job 2055908
  (CPU, 14 min). Same recipe, split and epochs; only the seed differs.
- Held-out "own clip found": original 57.1 %; seeds 1-10: 58.8, 55.8, 54.5, 58.1, 48.8, 57.5, 58.5, 59.5, 55.1, 59.8 %.
- Repeating seed 0 does not reproduce the original bit for bit (largest weight difference 1.2e-02, held-out 58.8 %):
  CPU training is not deterministic across machines.
- Nearest word, basic communication 200, 2 s windows, each seed vs the original: HS9OIBifQVw 38-66 % (mean 56 %),
  held-out DSWP codas 31-52 % (mean 40 %). All 11 maps agree on 17 % / 4 % of the windows.
- **`basic_communication_v2`** (`configs/vocab/`): the 200 words of v1 in the same order + 300 more = tiers
  20/50/100/200/500. Embedded with `embed_vocab.py --vocab basic_communication_v2 --encoders larger_clap_general
  --prompts word,sound`; its first 200 rows equal v1's (max difference 1.5e-07). v1 is untouched.
- Preview rebuilt for all 8 recordings (job 2055936): maps `res_nce_only_s<n>` (kind "retrained", vocabularies of
  `res_nce_only`) and the 500-word list, on `/whale` and `/whale-demo`.
