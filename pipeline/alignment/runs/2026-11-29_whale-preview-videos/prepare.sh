#!/bin/bash
# Prepare the uploaded sperm whale videos for the whale preview (workstation, CPU only: ffmpeg re-encode + audio).
set -euo pipefail
umask 002
cd $HOME/repos/HackaTUM2026-dogbridge
export PYTHONPATH=$PWD/src:$PWD/pipeline/audio TMPDIR=$HOME/tmp
mkdir -p $TMPDIR
PY=$HOME/miniconda3/envs/hk-text/bin/python
S=pipeline/alignment/scripts/whale_preview.py
NOTE="a YouTube video; the maps and vocabularies were fitted on DSWP codas, not on this recording"
$PY -s $S prepare --id HS9OIBifQVw --keep-audio --youtube HS9OIBifQVw --video "$HOME/.claude/uploads/0cadeeb6-5d40-56af-9b6a-1f0bd2727c2d/482a016f-The_Sound_of_Sperm_Whales___WHALEZONE.TV_HS9OIBifQVw.webm"
$PY -s $S prepare --id N144xRl1FOQ --youtube N144xRl1FOQ --note "$NOTE" --title "When a baby sperm whale decides that you're now best friends and wants to play (li karlsen)" --video "$HOME/.claude/uploads/8a7856e4-4bea-5524-9d4a-1f6037572448/e1cd6841-When_a_baby_sperm_whale_decides_that_you_re_now_best_friends_and_wants_to_play___-___li_karlsen_N144xRl1FOQ.mp4"
$PY -s $S prepare --id 8l-wwRC1ClU --youtube 8l-wwRC1ClU --note "$NOTE" --title "You Won't Believe the Sound of a Sperm Whale" --video "$HOME/.claude/uploads/8a7856e4-4bea-5524-9d4a-1f6037572448/494d511b-You_Won_t_Believe_the_Sound_of_a_Sperm_Whale_8l-wwRC1ClU.mp4"
$PY -s $S prepare --id g6pqv5W3rjw --youtube g6pqv5W3rjw --note "$NOTE" --title "Being clicked by a sperm whale is such an experience (Dominica)" --video "$HOME/.claude/uploads/8a7856e4-4bea-5524-9d4a-1f6037572448/789d299a-Being_clicked_by_a_sperm_whale_is_such_an_experience_spermwhale_dominica_whales_ocean_snorkel_g6pqv5W3rjw.mp4"
$PY -s $S prepare --id g_jijaidSbo --youtube g_jijaidSbo --note "$NOTE" --title "A Very Communicative Sperm Whale" --video "$HOME/.claude/uploads/8a7856e4-4bea-5524-9d4a-1f6037572448/a80bf0c7-A_Very_Communicative_Sperm_Whale_g_jijaidSbo.mp4"
echo "prepared all $(date)"
