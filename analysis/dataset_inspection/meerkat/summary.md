# MeerKAT (animal2vec) 10 s / 8 kHz release 2024-06-12 - summary

full pass over all 384,592 lbl/*.h5 files (measured); WAV header check on random sample n=2000 (seed 0) plus zip member sizes for all WAVs

- Clips: 384592 (1068.31 h); with >=1 event: 66397 (17.26%, 184.44 h); events: 254069 (47184.0 s of labelled sound)
- WAV: sample n=2000 all 8000 Hz, mono, 80000 frames (10.0 s), 0 errors; zip sizes for ALL wavs: 160044 B x 353319 (PCM_16), 240044 B x 31273 (PCM_24) -> all 10 s mono 8 kHz, mixed bit depth
- Docs: none (zip only contains wav/08000Hz/*.wav and lbl/08000Hz/*.h5; no README/metadata, no individual/session/date info; ids are random 32-char strings)
- h5 keys: lbl: event label string (bytes/object); float64 empty array when clip has no events; lbl_cat: int64 class index (0..10), 1:1 with lbl; foc: int64 1=focal (collar-wearing animal), 0=non-focal (nearby group member); start_time_lbl/end_time_lbl: float64 seconds within 10 s clip; start_frame_lbl/end_frame_lbl: int64 sample index at 8 kHz (=time*8000); attrs: none
- Focal: {0: 130955, 1: 123114}
- Events per labelled clip: {'n': 66397.0, 'min': 1.0, 'p5': 1.0, 'median': 2.0, 'mean': 3.8265, 'p95': 13.0, 'max': 69.0}
- Classes per labelled clip: {1: 44725, 2: 13877, 3: 5441, 4: 1815, 5: 444, 6: 85, 7: 8, 8: 1, 9: 1}
- Overlap: {'events_overlapping_any': 11324, 'events_overlapping_other_class': 9789, 'events_overlapping_same_class': 1776, 'exact_duplicate_events': 214, 'events_overlapping_event_of_other_focal_status': 3837}; truncated at clip edge: 8798

## Classes

|lbl|cat|meaning|events|%|clips|focal|non-focal|dur median s|dur p5-p95 s|max s|<=1s|>1s|truncated|overlap other cls|usable 1s|usable 1s clean|clean & focal|
|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|
|cc|3|close call|111728|43.98|44814|58520|53208|0.115|0.057-0.188|6.831|111693|35|2447|1539|99541|91184|49232|
|sn|2|short note|67387|26.52|14786|26696|40691|0.037|0.021-0.065|3.778|67363|24|511|1461|60549|42728|17900|
|soc|8|social call|24219|9.53|7672|4727|19492|0.216|0.062-0.545|5.9|24151|68|1194|1304|21182|14012|2836|
|oth|5|other / unclassified meerkat call|13946|5.49|8337|8200|5746|0.13|0.0363-0.284|4.797|13933|13|391|337|12384|7504|4692|
|synch|1|synch marker (presumed recording-synchronisation signal, ~1.3 s, 99.7% focal; not a meerkat call type - verify in paper)|9989|3.93|9976|9964|25|1.258|0.3334-2.224|4.865|2956|7033|2413|2601|1395|988|987|
|al|7|alarm call|8333|3.28|2081|3461|4872|0.112|0.048-0.351|1.943|8328|5|208|260|7431|5896|2584|
|agg|9|aggression call|6395|2.52|2185|2826|3569|0.128|0.035-0.6923|4.758|6320|75|279|485|5564|3207|1464|
|mo|6|move call|5306|2.09|3098|2170|3136|0.182|0.082-0.3167|2.846|5302|4|200|172|4711|3230|1506|
|eating|10|eating sound|3779|1.49|3317|3758|21|1.021|0.2019-4.3233|9.227|1862|1917|1050|145|1306|1232|1227|
|beep|0|beep (presumed technical synchronisation beep, co-occurs with synch; not a meerkat call)|2155|0.85|2016|2154|1|0.3|0.046-0.3|0.657|2155|0|71|1469|1934|105|105|
|ld|4|lead call|832|0.33|583|638|194|0.201|0.125-0.3404|0.649|832|0|34|16|739|548|440|

usable 1s = duration <=1 s, not touching clip edge, 1 s window centred on event fits in clip; clean = additionally no other-class event inside that 1 s window.

## Most common label sets per clip

- cc: 29782
- synch: 4397
- sn: 3752
- eating: 2856
- cc+sn: 2553
- cc+synch: 2062
- cc+oth: 1853
- cc+soc: 1486
- oth: 1245
- sn+soc: 1111
- soc: 996
- beep+synch: 953
- cc+sn+soc: 837
- cc+oth+sn: 738
- oth+sn: 725
- al: 649
- mo: 558
- beep+cc+synch: 446
- agg+cc: 444
- cc+oth+soc: 380
- oth+sn+soc: 368
- cc+oth+sn+soc: 360
- mo+sn: 348
- cc+mo: 330
- agg: 305