"""Relevance criteria for the sperm-whale vocabulary audit.

WRITTEN BEFORE ANY WORD LIST WAS OPENED (only the JSON key structure, the list lengths and five random rows of the
WordNet word table had been looked at). Not edited afterwards: `audit.py` stores this file's sha256 in summary.json.

What is known about sperm whale codas (the basis of the lists):
- A coda is a short (< ~2 s) stereotyped train of 3-40 broadband, impulsive clicks. To a human ear it sounds like
  tapping / knocking / ticking / hammering ("carpenter fish"), Morse code, a creaking door when clicks come fast.
- Coda types are defined by the NUMBER of clicks and their RHYTHM and TEMPO (e.g. "1+1+3", "5R" = five regular);
  recent work adds rubato and ornamentation and speaks of a combinatorial "phonetic alphabet" / "coda vowels".
- Codas are exchanged between animals (duets, overlapping, chorusing, turn-taking), mostly while socialising at the
  surface; they mark vocal CLAN (dialects, culturally learned), social UNIT (matrilineal family) and individual
  identity, and go with bonding, reunions, group cohesion, calf care, and the start / end of foraging dives.
- The animal is a deep-diving marine mammal recorded under water with a hydrophone; it echolocates for squid.

Matching rule (fixed here): a pool word (lower-case WordNet lemma of one or two tokens) belongs to a category when
any of its tokens (split on space and hyphen) is an inflected form of a listed stem, or the whole word equals a
listed phrase. Inflections: plural -s / -es, -ing, -ed (final consonant doubled for consonant-vowel-consonant
monosyllables, final e dropped, y -> ies / ied). A stem written "=x" matches only x and its plural. Derived forms
(-er, -ic, ...) count only if listed. A word may belong to several categories.

Categories
  how it sounds .......... A  click-train acoustics (impulsive / percussive sounds and things that make them)
                           B  rhythm, counting, pattern, code
  where / what it is ..... Dm marine setting           Da the animal itself (and its prey / relatives)
  what it could mean ..... C  communication, signalling
                           E  social and behavioural meanings a sperm whale biologist would recognise
Supergroups: HOW = A|B, SOURCE = Dm|Da, MEANING = C|E, ANY = all six.
Contrast categories (NOT relevant; they measure the trivial explanations):
  G  other sound words (tonal, vocal, noise; nothing click-like)  -> "CLAP just picks words about sounds"
  M  machines, vehicles, tools, weapons                            -> "CLAP hears mechanical noise"
  F  food and cooking                                              -> placebo, should show nothing

Analysis plan (fixed here)
1. Per list (configuration) and per primary test (A, B, C, Dm, Da, E, HOW, SOURCE, MEANING, ANY): one-sided
   hypergeometric test of the number of category words in the list against the pool the list was chosen from.
   Family = all whale lists x 10 primary tests. Report Bonferroni and Benjamini-Hochberg (q < 0.05) counts.
   The same for the contrast categories G, M, F, reported next to them.
2. A category "passes" only if (i) lists pass after correction AND (ii) its enrichment is clearly larger than that of
   the contrast categories G / M, AND (iii) for a claim of whale-specificity, larger in the whale run than in the
   control animals for matched configurations (paired over configurations).
3. wn_rel is chosen with the audio, so it gets two numbers: enrichment of the pool against wn, and of the list
   against the (rebuilt) pool.
4. Factor effects (prompt, pool, map, method, size) are compared on per-list z-scores with paired / blocked rank
   tests; lists share words, so these p-values are optimistic and are read as such.
"""

A = """click clack tick ticktock ticktack tap rap knock rattle clatter crackle crack pop snap patter pitter-patter
drum drumbeat drummer beat pulse pulsation throb thump hammer bang percussion percussive staccato castanets
=castanet typewriter typing woodpecker metronome clapper clap rat-a-tat tattoo creak chatter clicking ticking
tapping knocking rapping clicker ticker knocker hoofbeat footstep footfall heartbeat gallop clip-clop drip dripping
raindrop telegraph tap-dance =clock stutter sputter flick snick clop""".split()

B = """rhythm rhythmic rhythmical tempo cadence meter metre beat pulse pattern sequence series succession
repetition repeat repetitive interval pause timing count counting number numeral tally code morse cipher
syncopation syncopate regular regularity periodic burst =one =two =three =four =five =six =seven =eight =nine =ten
twice thrice double triple pair triplet quintet quartet measure measured rate sequential serial recurrent
recurrence cycle cyclic alternate alternation punctuate punctuation pacing""".split()

C = """communicate communication communicative signal message call language speech speak talk conversation converse
dialogue dialog dialect vocal vocalization vocalize voice utterance utter greet greeting answer reply respond
response exchange duet chorus word phrase sentence syllable alphabet vowel consonant phoneme phonetic name
announce announcement broadcast transmit transmission telegraph telegram chat chatter discourse cue alarm warning
warn summon beckon hail caller speaker signaling signalling calling talking speaking tongue idiom vocabulary
grammar syntax linguistic telegraphy semaphore""".split()

Dm = """sea ocean oceanic marine underwater undersea submarine =deep depth dive diver diving water watery wave
swim swimmer swimming seawater tide surf submerge submerged plunge bubble splash sonar echo echolocation
hydrophone aquatic pelagic abyss abyssal offshore saltwater brine current =gulf =reef""".split()

Da = """whale sperm cetacean dolphin porpoise orca killer leviathan spermaceti ambergris blubber fluke blowhole spout
mammal mammalian animal creature beast squid octopus cuttlefish =seal walrus manatee shark fish whaler whaling
calf beluga narwhal baleen""".split()
Da_phrases = ["sperm whale", "killer whale", "sea animal", "sea creature", "marine animal", "marine mammal"]

E = """clan tribe tribal family familial kin kinship kindred kinsman relative mother maternal motherhood matriarch
matriarchal grandmother calf baby infant offspring juvenile group unit herd pod community society social sociable
socialize bond bonding identity identify identification recognition recognize member membership companion
companionship together togetherness gathering reunion reunite greet greeting welcome farewell culture cultural
tradition traditional dialect imitate imitation mimic mimicry learn babysitter nurse nursing care forage hunt
hunting coordinate coordination synchronize synchronization synchronous unison cooperate cooperation cooperative
affiliation belong friend friendship ally contact cohesion cohesive name individual signature solidarity
belonging allegiance""".split()

G = """sound noise noisy hum buzz roar whistle hiss squeak squeal howl bark growl scream shriek cry whine moan groan
rumble ring chime bell song sing singer music musical melody tone chirp tweet twitter whisper murmur shout yell
laugh laughter bellow wail honk beep siren thunder boom crash whir drone purr snore cough sneeze trill warble
croak quack moo bleat neigh meow sigh hoot screech snarl grunt squawk yelp whimper sob loud quiet silence silent
audible resonance resonant reverberate reverberation tinkle jingle clang clank gong horn trumpet flute violin
guitar piano organ din racket uproar clamor hubbub""".split()

M = """engine motor machine machinery mechanical train locomotive railway railroad car automobile truck lorry bus
motorcycle airplane aeroplane plane aircraft helicopter jet rocket boat ship vessel steamer tractor drill saw
chainsaw gun rifle pistol shot gunshot gunfire cannon bomb explosion explode generator pump turbine propeller
fan compressor mower lawnmower vacuum printer factory mill tool wrench lathe grinder traffic vehicle tank
=press conveyor elevator crane bulldozer""".split()

F = """food bread cheese butter meat beef pork chicken egg milk cream sugar salt pepper flour rice pasta soup stew
sauce salad fruit apple orange banana lemon vegetable potato tomato onion carrot cook cooking bake baking fry
roast boil recipe meal breakfast lunch dinner supper dessert cake pie cookie candy chocolate coffee tea wine beer
kitchen oven stove pan pot plate dish spoon fork knife restaurant menu cuisine taste flavor delicious snack
sandwich bacon ham sausage""".split()

CATEGORIES = {"A": A, "B": B, "C": C, "Dm": Dm, "Da": Da, "E": E, "G": G, "M": M, "F": F}
PHRASES = {"Da": Da_phrases}
SUPER = {"HOW": ["A", "B"], "SOURCE": ["Dm", "Da"], "MEANING": ["C", "E"], "ANY": ["A", "B", "C", "Dm", "Da", "E"]}
PRIMARY = ["A", "B", "C", "Dm", "Da", "E", "HOW", "SOURCE", "MEANING", "ANY"]
CONTRAST = ["G", "M", "F"]
NAMES = {"A": "click-train acoustics", "B": "rhythm / count / pattern / code", "C": "communication / signalling",
         "Dm": "marine setting", "Da": "the animal itself", "E": "social / behavioural meaning",
         "HOW": "how it sounds (A|B)", "SOURCE": "where / what it is (Dm|Da)", "MEANING": "what it could mean (C|E)",
         "ANY": "any of A-E", "G": "contrast: other sound words", "M": "contrast: machines / vehicles",
         "F": "contrast: food (placebo)"}


def _cvc(s):
    import re
    return re.fullmatch(r"[^aeiou]*[aeiou][^aeiouwxy]", s) is not None


def forms(stem):
    """All tokens that count as `stem`."""
    if stem.startswith("="):
        s = stem[1:]
        return {s, s + "s", s + "es"} if s[-1] in "sxzh" else {s, s + "s"}
    s, out = stem, {stem}
    out.add(s + "es" if (s.endswith(("s", "x", "z", "ch", "sh")) or s.endswith("o")) else s + "s")
    if s.endswith("o"):
        out.add(s + "s")
    if s.endswith("y") and len(s) > 2 and s[-2] not in "aeiou":
        out |= {s[:-1] + "ies", s[:-1] + "ied", s + "ing"}
    elif s.endswith("e"):
        out |= {s + "d", s[:-1] + "ing"}
    elif _cvc(s):
        out |= {s + s[-1] + "ing", s + s[-1] + "ed"}
    else:
        out |= {s + "ing", s + "ed"}
        if s[-1] not in "aeiou" and s[-2:-1] in tuple("aeiou"):      # signal -> signalled, travel -> travelled
            out |= {s + s[-1] + "ing", s + s[-1] + "ed"}
    return out


def build():
    """category -> (set of matching tokens, set of matching whole phrases)."""
    out = {}
    for c, stems in CATEGORIES.items():
        toks = set()
        for st in stems:
            toks |= forms(st)
        out[c] = (toks, set(PHRASES.get(c, [])) | {st.lstrip("=") for st in stems if " " in st})
    return out


def categories_of(word, table=None):
    """Set of base categories of one pool word."""
    import re
    table = table or build()
    toks = [word] + re.split(r"[ -]", word)
    return {c for c, (ts, ph) in table.items() if word in ph or any(t in ts for t in toks)}
