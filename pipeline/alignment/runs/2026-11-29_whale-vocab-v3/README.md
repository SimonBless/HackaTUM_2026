# basic_communication_v3: the 500-word list restricted to a sperm whale's world (2026-11-29, asked by a teammate)

`configs/vocab/basic_communication_v3.yaml`: basic_communication_v2 with 113 of its 500 words replaced (tier 100: 3,
tier 200: 25, tier 500: 85); `replacements.csv` lists every removed word and what took its place. Removed: land and
plants, fire, limbs whales lack, tools, trade, law and other human institutions. Added: ocean places, sea animals,
whale body parts, sounds (click, echo, buzz, rhythm ...), whale actions (breach, spyhop, lobtail ...), ships and gear.
Tiers 20 and 50 are unchanged, so v3 differs from v1/v2 from the 100-word size on.

Embedded with `embed_vocab.py --vocab basic_communication_v3 --encoders larger_clap_general --prompts word,sound`
(HK_WORK/vocab/basic_communication_v3). Preview rebuilt for all 8 recordings (job 2055980); shown on /whale
("Whale-world list") and on /whale-demo (group "Whale world": 100, 200, 500 words).
