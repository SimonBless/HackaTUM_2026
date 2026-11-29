# iNatSoundsMini

Source: `mteb/INatSoundsMini` @ `63416d55da8fe9f7043e9396edaa7957cad7950c`  
Licence: not stated on HF card; iNatSounds (Chasmai et al., NeurIPS 2024 D&B) recordings carry per-file CC0/CC BY/CC BY-NC licences from iNaturalist observers

All numbers are **measured over all rows** (headers decoded with soundfile) unless marked as estimate/external.

## Rows and durations

- Rows: 4096 (test: 2048, train: 2048)
- Duration (all rows): min 0.886s / p5 3.43 / median 14.31 / mean 19.47 / p95 50.43 / max 890.0s; total 22.15 h (n=4096)
  - test: min 0.886s / p5 3.43 / median 14.31 / mean 19.47 / p95 50.42 / max 890.0s; total 11.07 h (n=2048)
  - train: min 0.886s / p5 3.43 / median 14.31 / mean 19.47 / p95 50.42 / max 890.0s; total 11.07 h (n=2048)
- Sample rates (Hz: n): {22050: 4096}
- Channels: {1: 4096}
- Codec: {'WAV/PCM_16': 4096}; decode errors: 0; encoded size 3.52 GB

## Duplicates / leakage (md5 of encoded audio bytes)

```
{
 "n_rows": 4096,
 "n_unique_audio": 2048,
 "dup_groups_by_split_combo": {
  "test+train": 2048
 },
 "n_audio_with_conflicting_labels": 0
}
```

- **train and test are byte-identical** (each of the 2048 unique clips appears once in train and once in test; same labels, same file names). Effective size: 2048 clips, 11.07 h.
- HF card declares only a 'train' split (2048 rows) but test-* shards (2048 rows) are present

## Labels

- Classes: **1212** species (column `label`, scientific binomial). Per class in ONE split: min 1 / median 1 / max 11; classes with >=20: 0, >=100: 0.
- Distribution of clips/species (train): {1: 709, 2: 283, 3: 150, 4: 41, 5: 21, 6: 6, 7: 1, 11: 1}
- Recording-level (weak) labels: one species per (often long) recording, single-label; no call types, no events.
- Taxonomy (EXTERNAL: GBIF species/match + manual fixes ['Chloris chloris', 'Daptrius chimachima', 'Daptrius chimango']; common names: iNaturalist /v1/taxa): 38 orders, 168 families, 633 genera.

| tax_class | n_species | n_clips_train | hours_train | n_orders | n_families |
|---|---|---|---|---|---|
| Aves | 939 | 1612 | 8.63 | 24 | 121 |
| Amphibia | 118 | 206 | 1.16 | 1 | 19 |
| Insecta | 111 | 164 | 0.89 | 3 | 7 |
| Mammalia | 41 | 62 | 0.37 | 8 | 18 |
| Reptilia | 3 | 4 | 0.02 | 2 | 3 |

- Target genera present: {'Taeniopygia': [], 'Suricata': [], 'Rousettus': [], 'Pteronura': [], 'Orcinus': [], 'Macaca': ['Macaca cyclopis'], 'Canis': ['Canis aureus', 'Canis familiaris', 'Canis latrans', 'Canis lupus']}
- GBIF non-exact matches: [{'label': 'Aramides cajaneus', 'gbif_matchType': 'FUZZY', 'gbif_species': 'Aramides cajanea'}, {'label': 'Chloris chloris', 'gbif_matchType': 'NONE', 'gbif_species': nan}, {'label': 'Corcorax melanorhamphos', 'gbif_matchType': 'FUZZY', 'gbif_species': 'Corcorax melanoramphos'}, {'label': 'Daptrius chimachima', 'gbif_matchType': 'HIGHERRANK', 'gbif_species': nan}, {'label': 'Daptrius chimango', 'gbif_matchType': 'HIGHERRANK', 'gbif_species': nan}, {'label': 'Magicicada cassinii', 'gbif_matchType': 'FUZZY', 'gbif_species': 'Magicicada cassini'}, {'label': 'Phylloscopus sibilatrix', 'gbif_matchType': 'FUZZY', 'gbif_species': 'Phylloscopus sibillatrix'}, {'label': 'Tibicinoides vanduzeei', 'gbif_matchType': 'HIGHERRANK', 'gbif_species': nan}]

- iNaturalist common names found for 1162/1212 labels.

### Top 20 species (train counts)

| label | n | tax_class | gbif_order | gbif_family | inat_common_name |
|---|---|---|---|---|---|
| Catharus ustulatus | 11 | Aves | Passeriformes | Turdidae | Swainson's Thrush |
| Hyla arborea | 7 | Amphibia | Anura | Hylidae | European Tree Frog |
| Zonotrichia leucophrys | 6 | Aves | Passeriformes | Passerellidae | White-crowned Sparrow |
| Sturnella neglecta | 6 | Aves | Passeriformes | Icteridae | Western Meadowlark |
| Setophaga americana | 6 | Aves | Passeriformes | Parulidae | Northern Parula |
| Picus viridis | 6 | Aves | Piciformes | Picidae | Eurasian Green Woodpecker |
| Canis latrans | 6 | Mammalia | Carnivora | Canidae | Coyote |
| Turdus viscivorus | 6 | Aves | Passeriformes | Turdidae | Mistle Thrush |
| Vireo solitarius | 5 | Aves | Passeriformes | Vireonidae | Blue-headed Vireo |
| Seiurus aurocapilla | 5 | Aves | Passeriformes | Parulidae | Ovenbird |
| Passerina cyanea | 5 | Aves | Passeriformes | Cardinalidae | Indigo Bunting |
| Corvus ossifragus | 5 | Aves | Passeriformes | Corvidae | Fish Crow |
| Gastrophryne carolinensis | 5 | Amphibia | Anura | Microhylidae | Eastern Narrow-mouthed Toad |
| Empidonax virescens | 5 | Aves | Passeriformes | Tyrannidae | Acadian Flycatcher |
| Spizella pusilla | 5 | Aves | Passeriformes | Passerellidae | Field Sparrow |
| Piranga olivacea | 5 | Aves | Passeriformes | Cardinalidae | Scarlet Tanager |
| Melanerpes carolinus | 5 | Aves | Piciformes | Picidae | Red-bellied Woodpecker |
| Piranga ludoviciana | 5 | Aves | Passeriformes | Cardinalidae | Western Tanager |
| Troglodytes hiemalis | 5 | Aves | Passeriformes | Troglodytidae | nan |
| Molothrus ater | 5 | Aves | Passeriformes | Icteridae | Brown-headed Cowbird |

### Bottom 20 species (train counts)

| label | n | tax_class | gbif_order | gbif_family | inat_common_name |
|---|---|---|---|---|---|
| Curruca nisoria | 1 | Aves | Passeriformes | Sylviidae | Barred Warbler |
| Burhinus oedicnemus | 1 | Aves | Charadriiformes | Burhinidae | Eurasian Stone-curlew |
| Atrapsalta fuscata | 1 | Insecta | Hemiptera | Cicadidae | Small Bark Squeaker |
| Anaxyrus terrestris | 1 | Amphibia | Anura | Bufonidae | Southern Toad |
| Horornis fortipes | 1 | Aves | Passeriformes | Cettiidae | Brownish-flanked Bush Warbler |
| Spizella pallida | 1 | Aves | Passeriformes | Passerellidae | Clay-colored Sparrow |
| Synallaxis azarae | 1 | Aves | Passeriformes | Furnariidae | Azara's Spinetail |
| Centropus phasianinus | 1 | Aves | Cuculiformes | Cuculidae | Pheasant Coucal |
| Dicaeum hirundinaceum | 1 | Aves | Passeriformes | Dicaeidae | Mistletoebird |
| Saltator similis | 1 | Aves | Passeriformes | Thraupidae | Green-winged Saltator |
| Leiothrix lutea | 1 | Aves | Passeriformes | Leiothrichidae | Red-billed Leiothrix |
| Pycnonotus capensis | 1 | Aves | Passeriformes | Pycnonotidae | Cape Bulbul |
| Cinnyris chalybeus | 1 | Aves | Passeriformes | Nectariniidae | Southern Double-collared Sunbird |
| Hyla gratiosa | 1 | Amphibia | Anura | Hylidae | nan |
| Gryllotalpa gryllotalpa | 1 | Insecta | Orthoptera | Gryllotalpidae | European Mole Cricket |
| Prinia subflava | 1 | Aves | Passeriformes | Cisticolidae | Tawny-flanked Prinia |
| Himantopus leucocephalus | 1 | Aves | Charadriiformes | Recurvirostridae | Pied Stilt |
| Acrocephalus agricola | 1 | Aves | Passeriformes | Acrocephalidae | Paddyfield Warbler |
| Magicicada cassinii | 1 | Insecta | Hemiptera | Cicadidae | Cassin's 17-year Cicada |
| Kaloula borealis | 1 | Amphibia | Anura | Microhylidae | Boreal Digging Frog |

Full per-species table: label_taxonomy.csv; all per-species train counts: summary.json -> labels_train_counts_all.
