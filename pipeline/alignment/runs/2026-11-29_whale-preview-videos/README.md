# Whale preview: four more videos, and every video in the page's own player (2026-11-29)

Asked by a teammate: add four uploaded sperm whale videos to the whale dashboard's preview, and play all videos (also
HS9OIBifQVw, which used the YouTube embed) in the page's own player so the translated word can follow the picture.

- `prepare.sh` (workstation, CPU): re-encodes each upload (AV1) to H.264 + AAC MP4, long side 1280 px, and decodes its
  audio for embedding. HS9OIBifQVw keeps its earlier `source.wav` and embeddings (`--keep-audio`; md5 unchanged,
  `logs/hs9_source_md5_before.txt`).
- Slurm job 2055831: `whale_preview.sbatch N144xRl1FOQ 8l-wwRC1ClU g6pqv5W3rjw g_jijaidSbo HS9OIBifQVw dswp_heldout`
  (WhAM layer 19 and CLAP embeddings for the four new recordings, then one build for all six recordings: every map
  fitted once, as in the earlier preview).
- Outputs: `HK_WORK/dog_bridge/whale_preview/<id>/` (video.mp4, source.wav, emb_*.npz) and
  `HK_FLEET_PUBLISH/whale/<id>/` (index.json, map_<map>.json, video.mp4).

| id | title | length |
|---|---|---:|
| N144xRl1FOQ | When a baby sperm whale decides that you're now best friends and wants to play (li karlsen) | 15.2 s |
| 8l-wwRC1ClU | You Won't Believe the Sound of a Sperm Whale | 103.2 s |
| g6pqv5W3rjw | Being clicked by a sperm whale is such an experience (Dominica) | 19.4 s |
| g_jijaidSbo | A Very Communicative Sperm Whale | 44.1 s |
| HS9OIBifQVw | The Sound of Sperm Whales, WHALEZONE.TV (re-encoded from the earlier upload) | 146.6 s |

## Result

- Job 2055831 COMPLETED in 7 min (node10): the four new recordings embedded, 13 maps x 62 vocabularies applied to all six
  recordings, published to `HK_FLEET_PUBLISH/whale/<id>/` with `video.mp4`.
- The dashboard server (`fleet/dashboard/server.py`) now answers byte ranges (206 / 416, `Accept-Ranges`) for its static
  files and serves `.mp4`; browsers need ranges to seek in a video. Deployed and restarted 2026-11-29 02:57.
- `whale.html`: recordings with a video play in the page's own `<video>` player; the current word is drawn over the
  video and updated once per frame; the YouTube embed is only used for a recording without a video file.
- Browser check (`browser_check.js`, headless Google Chrome `/usr/bin/google-chrome` driven by `playwright-core`, run
  twice): for all five videos the video and audio lengths agree (to 0.01 s), clicking a word seeks the video there and
  the caption shows that word, and while playing the caption equals the segment under the playhead in 25 of 25 samples.
  The stand-in DSWP recording still uses the audio player. Only console errors: `/favicon.ico` 404.

Re-run the check: `cd <dir with playwright-core installed> && node browser_check.js http://localhost:8766 <screenshot dir>`
(`npm install playwright-core@1`; no browser download needed).

## Top 5 next to the video (2026-11-29, asked by a teammate)

- Layout: top 1 (after clean-up) stays inside the video; to the right, the 5 nearest words of the window under the
  playhead with their similarities; the full translation sequence under the video.
- `whale_preview.py build` now stores the 5 nearest words per window (`windows[size] = {k, pred, sim}`, window-major).
  Rebuilt in job 2055856 (COMPLETED, 2 min, all six recordings). Data per map and recording grew about 4.6 times
  (147 s video: 1.4 -> 6.5 MB per map).
- Browser check (`browser_check.js`) on all five videos: caption = segment under the playhead 25/25; top-5 panel =
  the 5 nearest words of the window under the playhead 25/25; its rank 1 = that window's raw word 25/25.
- The non-linear maps are re-trained in every build (seed 0, but different GPU), so their words shift a little
  between builds: HS9OIBifQVw with the strongest map gave 79 segments before this rebuild and 72 after.

## Audio recordings get a stage; the preview stops re-training maps (2026-11-29, asked by a teammate)

**Audio.** The audio player of `dswp_heldout` had zero width (an `<audio>` with `width:100%` inside a `max-content`
grid column), so nothing could be seen or pressed. Audio recordings now have a stage like the videos: the recording's
spectrogram (`whale_preview.py stage`, 80 px per second, `spectrogram.png`) scrolls past a fixed playhead, a box marks
the window being translated, the top-1 word is drawn over it, a click seeks, the audio controls sit below.
`browser_check_audio.js`: caption 25/25, top 5 25/25, spectrogram offset within 0.1 s 25/25, playhead inside the
window box 25/25, click-to-seek lands where expected.

**Why the words changed between builds, and the fix.** Every build re-trained the non-linear maps, and builds ran on
different GPUs. a teammate saw the translation of HS9OIBifQVw change (strongest map, basic communication 200, 2 s / 0.5 s).
Now `build` trains nothing: `stored_map()` loads the weights that the experiment runs saved
(`HK_WORK/dog_bridge/2026-11-28_bridge_dswp_wham[__nce|__mlp2]/maps/<key>.npz`), i.e. the maps the vocabularies were
built with. Checked: a loaded map reproduces the run's stored outputs (`Y/dswp/<key>.npy`, float16) exactly for at
least 99.7 % of the numbers and within one float16 step for the rest. The selector's "own clip found" is now each
stored map's own held-out score (this changed one label: ridge + MLP correction 52.2 % -> 49.5 %).

Nearest word equal, HS9OIBifQVw, previous build (re-trained, job 2055856) vs stored maps (`compare_builds.py`):

| Map | all vocabularies and window sizes | basic communication 200, 2 s |
|---|---:|---:|
| ridge, reduced rank 32 / 128, rotation, ridge + MLP correction, CLAP, the three unpaired maps | 100 % | 100 % |
| ridge + MLP correction + contrastive | 86.2 % | 77.4 % |
| ridge + MLP correction, contrastive only (strongest) | 47.4 % | 57.2 % |
| two-layer MLP + contrastive | 28.4 % | 9.0 % |
| two-layer MLP | 9.7 % | 24.0 % |

So two training runs of the same recipe agree on about half of the windows of this (out-of-distribution) video for
the strongest map, and on far fewer for the plain MLPs: the word a window gets depends on the training run.

Rebuild stability with stored maps: jobs 2055868 (Quadro RTX 6000, published) and 2055869 (A40, scratch copy), all 6
recordings x 13 maps: nearest word equal in 5,248,661 of 5,248,672 windows (the 11 are exact ties), similarities
differ by at most 0.001. Final published build: job 2055871.
