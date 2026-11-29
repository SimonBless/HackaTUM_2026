# Zebra finch vocalization library (Elie & Theunissen) - summary

every WAV in AdultVocalizations.zip and ChickVocalizations.zip decoded (measured, not sampled)

- Files: 3433 (adult 2969, chick 464); all decode; 48 exact-duplicate audio pairs -> 3385 unique clips
- Format: {44100: 3433} Hz, channels {2: 3408, 1: 25}, PCM_16. stereo channels never identical; median inter-channel corr 0.39; ch2/ch1 RMS median 0.86 -> two different microphones/channels, not dual-mono
- Duration (s): min=0.0325, p5=0.059, median=0.1542, mean=0.4119, p95=1.9677, max=15.6629, total_min=23.5683, n=3433.0
- Birds: 45 known IDs after normalisation (adult 33, chick 18) + 'Unknown*' IDs; raw ID strings 50
- Dates: 73 (110217..130521), bird-date sessions 240

## Call types

|code|meaning|files|unique|adult|chick|birds|seq files|median dur s|raw spellings|
|-|-|-|-|-|-|-|-|-|-|
|Ag|Wsst or aggressive call|200|198|200|0|22|0|0.234|Ag, AggC|
|Be|Begging call|274|261|25|249|15|274|1.223|BeggSeq, Beggseq|
|DC|Distance call|607|607|607|0|25|0|0.199|DC|
|Di|Distress call|20|18|20|0|10|0|0.354|DisC|
|LT|Long Tonal call|231|215|16|215|13|0|0.207|LTC|
|Ne|Nest call|580|578|580|0|20|183|0.11|Ne, NeArkC, NeKakleC, NeSeq, NekakleC, NestC, NestCSeq, NestCseq, NestSeq|
|So|Song|192|192|192|0|13|0|1.95|So, Song|
|Te|Tet call|613|613|613|0|24|0|0.104|Te, Tet, TetC|
|Th|Thuk call|301|289|301|0|12|0|0.067|ThuC, ThuckC, ThukC|
|Tu|Tuck call|240|240|240|0|13|0|0.067|TukC|
|Wh|Whine call|175|175|175|0|15|10|0.248|WC, Wh, Whi, WhiC, WhiCNestC, Whine, WhineC, WhineCSeq|

## Duration by age / seq

- adult: {'min': 0.0325, 'p5': 0.0576, 'median': 0.1276, 'mean': 0.339, 'p95': 1.6252, 'max': 11.7051, 'total_min': 16.7743, 'n': 2969.0}
- chick: {'min': 0.0737, 'p5': 0.1261, 'median': 0.2614, 'mean': 0.8785, 'p95': 2.8896, 'max': 15.6629, 'total_min': 6.794, 'n': 464.0}
- single: {'min': 0.0325, 'p5': 0.0576, 'median': 0.1268, 'mean': 0.3025, 'p95': 1.4388, 'max': 11.7051, 'total_min': 14.9556, 'n': 2966.0}
- seq: {'min': 0.0737, 'p5': 0.1582, 'median': 0.6543, 'mean': 1.1066, 'p95': 3.3033, 'max': 15.6629, 'total_min': 8.6127, 'n': 467.0}

## Clips per (bird, call type) (known birds only)

```
code        Ag  Be  DC  Di  LT  Ne  So  Te  Th  Tu  Wh
bird                                                  
BlaBla0506   6   0  21   1   0  35   4  13   5   0   9
BlaLbl8026   9   0  25   3   0  25   0  15   0   8   4
BluRas07dd  10   0  27   0   0  17   0  22   0  21   0
BluRas61dd  10   0  35   0   0  45  12  30   0   9   0
GraGra0201  12   0  41   2   0  41   0  35  47  21   7
GraGre0813   0  25   0   0   0   0   0   0   0   0   0
GraGre1001   0  27   0   0   0   0   0   0   0   0   0
GraLbl0457   9   0  26   0   0  35  15  24   0  12   4
GraRas1500   0   9   0   0   0   0   0   0   0   0   0
GraRas1600   0  15   0   0   0   0   0   0   0   0   0
GreGre2522   2   0   0   0   0   0   0  34   0   0   3
GreGre6364   0   0  14   0   0   0   0  29   0   0   0
GreOra1817  21   0  24   0   0  11   0  23  45  18   1
GreRas2400   0   0   2   0   0   0   0  34   0   0   0
GreWhi1242   1   0   3   0   0   0   0  26   0   0   0
HpiGra1004   0   0   0   0   0   0   0   0   0   0   8
HpiHpi4748  32   0  29   2   0  47  28  30  29  30  32
LblBla4419   3   0  40   0   0  58   5   0   0   0  18
LblBla4548   0   0  44   0   0  48  42  37   0   0  21
LblBlu1630   0  13   0   0  21   0   0   0   0   0   0
LblBlu1729   0  13   0   0   0   0   0   0   0   0   0
LblBlu1927   0  17   0   0   2   0   0   0   0   0   0
LblBlu2028   0  21   0   0  20   0   0   0   0   0   0
LblBlu6243   0  29   0   0  29   0   0   0   0   0   0
LblBlu6379   0  13   0   0  25   0   0   0   0   0   0
LblBlu6680   0  19   0   0  29   0   0   0   0   0   0
LblGre0000   0  12   0   0  20   0   0   0   0   0   0
LblGre0001   0  16   0   0  11   0   0   0   0   0   0
LblRas1800   0  25   0   0  11   0   0   0   0   0   0
LblRed0613  17   0  36   0   0  63  31  28  18   8  40
PurRas20dd   9   0  28   2   0   9   0  30   0   9   0
RedRas3600   0   0  10   0   0   0   5   0   0   0   0
WhiBlu0112   0  20   0   0  27   0   0   0   0   0   0
WhiBlu3414   0   0   0   0  23   0   0   0   0   0   0
WhiBlu3513   0   0   0   0   6   0   0   0   0   0   0
WhiBlu3615   0   0   0   0   7   0   0   0   0   0   0
WhiBlu4818   3   0   5   1   0   0   5  18   5   0   0
WhiBlu4917   1   0   9   1   0  20   0  17   8   0   0
WhiBlu5698   9   0  12   0   0  23   8  17   4   0  10
WhiGra0114   1   0   8   0   0   3   0   9   6   0   0
WhiLbl0010  15   0  26   1   0  32   5  27   0  26   0
WhiRas44dd   9   0  30   0   0  10   0  30  45  26   3
WhiWhi1415   1   0   5   1   0   7   0  23  25   0   1
YelGre5275   9   0  38   0   0  26  16  33  42  29  14
YelOra2575   7   0  47   2   0  20  16  29   0  23   0
```

## Duplicates

- ['LblRas1800_110225-Beggseq-07.wav', 'LblRas1800_110225-Beggseq-07.wav']
- ['Unknown000_110302-AggC-01.wav', 'Unknown_110302-AggC-01.wav']
- ['LblRas1800_110225-LTC-02.wav', 'LblRas1800_110225-LTC-02.wav']
- ['Unknown000_110405-ThuC-07.wav', 'Unknown_110405-ThuC-07.wav']
- ['Unknown000_110405-ThuC-01.wav', 'Unknown_110405-ThuC-01.wav']
- ['LblBlu1630_110225-LTC-06.wav', 'LblBlu1630_110225-LTC-06.wav']
- ['LblBlu1630_110225-LTC-15.wav', 'LblBlu1630_110225-LTC-15.wav']
- ['LblBlu2028_110225-LTC-03.wav', 'LblBlu2028_110225-LTC-03.wav']
- ['Unknown000_110405-ThuC-10.wav', 'Unknown_110405-ThuC-10.wav']
- ['LblBlu1630_110225-LTC-10.wav', 'LblBlu1630_110225-LTC-10.wav']
- ['Unknown000_110405-ThuC-02.wav', 'Unknown_110405-ThuC-02.wav']
- ['Unknown000_110405-ThuC-03.wav', 'Unknown_110405-ThuC-03.wav']
- ['LblBlu1630_110225-LTC-16.wav', 'LblBlu1630_110225-LTC-16.wav']
- ['LblBlu1729_110225-Beggseq-14.wav', 'LblBlu1729_110225-Beggseq-14.wav']
- ['LblBlu1927_110225-Beggseq-04.wav', 'LblBlu1927_110225-Beggseq-04.wav']
- ['LblBlu1927_110225-Beggseq-15.wav', 'LblBlu1927_110225-Beggseq-15.wav']
- ['LblBlu2028_110225-LTC-13.wav', 'LblBlu2028_110225-LTC-13.wav']
- ['Unknown000_110405-ThuC-11.wav', 'Unknown_110405-ThuC-11.wav']
- ['LblBlu1927_110225-Beggseq-02.wav', 'LblBlu1927_110225-Beggseq-02.wav']
- ['YelGre5275_110729-ThuckC-08.wav', 'YelGre5275_110729-ThuckC-09.wav']
- ['HPiHPi4748_110706-NestC-36.wav', 'HPiHPi4748_110706-WhineC-08.wav']
- ['Unknown000_110405-ThuC-05.wav', 'Unknown_110405-ThuC-05.wav']
- ['Unknown000_110405-ThuC-09.wav', 'Unknown_110405-ThuC-09.wav']
- ['Unknown000_110302-DisC-01.wav', 'Unknown_110302-DisC-01.wav']
- ['Unknown000_110405-ThuC-04.wav', 'Unknown_110405-ThuC-04.wav']
- ['LblBlu1927_110225-LTC-01.wav', 'LblBlu1927_110225-LTC-01.wav']
- ['LblBlu2028_110225-Beggseq-08.wav', 'LblBlu2028_110225-Beggseq-08.wav']
- ['LblBlu1630_110225-Beggseq-05.wav', 'LblBlu1630_110225-Beggseq-05.wav']
- ['GraGre1001_110217-Beggseq-12.wav', 'GraGre1001_110217-Beggseq-13.wav']
- ['Unknown000_110405-AggC-06.wav', 'Unknown_110405-AggC-06.wav']
- ['LblRas1800_110225-LTC-05.wav', 'LblRas1800_110225-LTC-05.wav']
- ['LblBlu1630_110225-Beggseq-01.wav', 'LblBlu1630_110225-Beggseq-01.wav']
- ['LblBlu1630_110225-LTC-12.wav', 'LblBlu1630_110225-LTC-12.wav']
- ['LblRas1800_110225-LTC-04.wav', 'LblRas1800_110225-LTC-04.wav']
- ['LblBlu1927_110225-Beggseq-10.wav', 'LblBlu1927_110225-Beggseq-10.wav']
- ['Unknown000_110405-ThuC-06.wav', 'Unknown_110405-ThuC-06.wav']
- ['LblBlu2028_110225-LTC-02.wav', 'LblBlu2028_110225-LTC-02.wav']
- ['LblRas1800_110225-LTC-06.wav', 'LblRas1800_110225-LTC-06.wav']
- ['Unknown00F_110405-NestC-02.wav', 'Unknown01F_110405-NestC-02.wav']
- ['LblBlu1729_110225-Beggseq-10.wav', 'LblBlu1729_110225-Beggseq-10.wav']
- ['Unknown000_110405-ThuC-08.wav', 'Unknown_110405-ThuC-08.wav']
- ['LblBlu2028_110225-LTC-14.wav', 'LblBlu2028_110225-LTC-14.wav']
- ['LblBlu1630_110225-Beggseq-02.wav', 'LblBlu1630_110225-Beggseq-02.wav']
- ['GraRas1500_110224-Beggseq-06.wav', 'GraRas1500_110224-Beggseq-06.wav']
- ['LblRas1800_110225-LTC-03.wav', 'LblRas1800_110225-LTC-03.wav']
- ['Unknown000_110302-DisC-02.wav', 'Unknown_110302-DisC-02.wav']
- ['LblBlu2028_110225-LTC-15.wav', 'LblBlu2028_110225-LTC-15.wav']
- ['Unknown00F_110405-NestC-01.wav', 'Unknown01F_110405-NestC-01.wav']

## Notes / pitfalls

- **sex**: Not encoded in file names; PDF says adult sex is known but gives no table. Inference only: zebra-finch song is male-only, so the 13 birds with Song files are male; Unknown00F/Unknown01F suffix may mean female (unconfirmed).
- **male_by_song**: ['BlaBla0506', 'BluRas61dd', 'GraLbl0457', 'HpiHpi4748', 'LblBla4419', 'LblBla4548', 'LblRed0613', 'RedRas3600', 'WhiBlu4818', 'WhiBlu5698', 'WhiLbl0010', 'YelGre5275', 'YelOra2575']
- **naming_pitfalls**: ['Separator "_" instead of "-" before VT (GraLbl0457, GreRas2400 files)', '7-digit date 1108201 (GreOra1817, 3 files)', 'Bird ID case variant HPiHPi4748 vs HpiHpi4748 (same bird, merged)', 'Bird IDs not 10 chars: Unknown, Unknown000, Unknown00F, Unknown01F; "dd" suffix IDs (BluRas07dd, ...)', 'VT spelling variants per type (see raw_spellings); 2013 recordings (GreGre2522/6364 ...) use 2-letter codes Ag/Te/Wh/Ne/So', 'Rendition suffixes: a/b/c letters, "cut", "_01" sub-segments of one sequence -> several files derive from one recording', 'WhiCNestC: one file with mixed Whine+Nest label (counted as Wh)']
- **duplicates**: 48 exact-duplicate audio pairs: 28 juvenile files (Beggseq/LTC of 6 chicks) are present in BOTH zips (the adult zip holds 25 Be + 16 LT files from these chicks, so they are chick calls), 15 Unknown_ vs Unknown000_ copies, 2 Unknown00F vs Unknown01F, and 3 within-bird pairs incl. one cross-label conflict HPiHPi4748 NestC-36 == WhineC-08
- **seq**: "seq" in VT marks sequences: all Begging files (274) plus 183 Nest and 10 Whine; seq median 0.65 s vs single-call median 0.13 s