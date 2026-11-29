"""POST HOC and subjective: my own reading of the 100 most often selected whale words (word_frequency.csv), made
AFTER the lists were read. It is a description, not a test; the tests use criteria.py only.
Labels: wet = water / liquid / aquatic things; crackle = frying, electrical or vinyl crackle; tick = ticking or
clicking objects, impulsive mechanical sounds; insect; sound = other sound words; none = no link I can see."""
from pathlib import Path

import pandas as pd

LABELS = {
    "wet": "water rain fish|rain dance|nozzle drown|watering place|boat swamp irrigate chlorine steaming viscosity boil "
           "irrigation dive sewage wash engulf barge toilet",
    "crackle": "sizzle fried electricity|electroshock therapy|sizzling electrical coil fry greasy cook|record player|spark "
               "voltage",
    "tick": "watch bicycle|day watch|snapshot winding telegraphy shatter midwatch rattlesnake mechanical mechanics cyclist",
    "insect": "insect bug",
    "sound": "buzz fuzzed silence bruit clamor silent screech",
}
HERE = Path(__file__).resolve().parent
lab = {}
for k, s in LABELS.items():
    for chunk in s.split("|"):
        chunk = chunk.strip()
        for w in ([chunk] if chunk in ("rain dance", "watering place", "electroshock therapy", "record player", "day watch")
                  else chunk.split()):
            lab[w] = k
F = pd.read_csv(HERE / "word_frequency.csv").head(100)
assert set(lab) <= set(F.word), set(lab) - set(F.word)
F["my_reading"] = F.word.map(lab).fillna("none")
F[["word", "my_reading", "categories", "whale_all_lists", "f_whale_wham", "f_whale_openwhistle", "f_dolphin",
   "f_land_animals_max", "kind", "rank_to_mean_whale"]].to_csv(HERE / "handread_top100.csv", index=False)
print(F.my_reading.value_counts().to_dict())
print(pd.crosstab(F.my_reading, F.kind))
