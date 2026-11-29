# Builds summary.json / summary.md from files_full.csv (produced by inspect_zf2.py, every file read).
import os
import pandas as pd, numpy as np, json, re
OUT=os.path.dirname(os.path.abspath(__file__))+'/'  # outputs live next to this script
df=pd.read_csv(OUT+'files_full.csv',dtype={'date':str,'rend':str})
MEAN={'Ag':'Wsst or aggressive call','Be':'Begging call','DC':'Distance call','Di':'Distress call','LT':'Long Tonal call',
'Ne':'Nest call','So':'Song','Te':'Tet call','Th':'Thuk call','Tu':'Tuck call','Wh':'Whine call'}
df['code']=df.vt_raw.str[:2].replace({'WC':'Wh'})
df['bird']=df.bird_raw.replace({'HPiHPi4748':'HpiHpi4748','Unknown':'Unknown000'})
df['is_seq']=df.vt_raw.str.lower().str.contains('seq')
df['subtype']=np.select([df.vt_raw.str.lower().str.contains('kakle'),df.vt_raw.str.contains('Ark'),df.vt_raw=='WhiCNestC'],['Kakle','Ark','Whine+Nest (mixed label)'],'')
df['cut']=df.rend.str.contains('cut')
df['unknown_bird']=df.bird.str.startswith('Unknown')
def q(s): return {k:round(float(v),4) for k,v in dict(min=s.min(),p5=s.quantile(.05),median=s.median(),mean=s.mean(),p95=s.quantile(.95),max=s.max(),total_min=s.sum()/60,n=len(s)).items()}
dup=df[df.audio_md5.duplicated(keep=False)].groupby('audio_md5').file.apply(list).tolist()
dfu=df.drop_duplicates('audio_md5')
S={'source':'every WAV in AdultVocalizations.zip and ChickVocalizations.zip decoded (measured, not sampled)',
 'n_files':len(df),'n_files_by_age':df.age.value_counts().to_dict(),'unparseable_audio':0,
 'sample_rates':df.sr.value_counts().to_dict(),'channels':df.ch.value_counts().to_dict(),'bit_depth':'PCM_16 (all files)',
 'stereo_note':'stereo channels never identical; median inter-channel corr %.2f; ch2/ch1 RMS median %.2f -> two different microphones/channels, not dual-mono'%(df.ch_corr.median(),(df.ch2_rms/df.ch1_rms).median()),
 'duration_s_all':q(df.dur),'duration_s_by_age':{a:q(g.dur) for a,g in df.groupby('age')},
 'duration_s_by_code':{c:q(g.dur) for c,g in df.groupby('code')},
 'duration_s_seq_vs_single':{('seq' if k else 'single'):q(g.dur) for k,g in df.groupby('is_seq')},
 'exact_duplicate_audio_pairs':len(dup),'duplicate_pairs':dup,'n_files_unique_audio':len(dfu),
 'raw_vt_strings':df.vt_raw.value_counts().to_dict(),'raw_bird_ids':df.bird_raw.value_counts().to_dict(),
 'n_birds_raw_ids':df.bird_raw.nunique(),'n_birds_normalized':int(df.bird.nunique()),
 'n_birds_known_ids':int(df[~df.unknown_bird].bird.nunique()),
 'birds_by_age':{a:int(g[~g.unknown_bird].bird.nunique()) for a,g in df.groupby('age')},
 'birds_in_both_ages':sorted(set(df[df.age=='adult'].bird)&set(df[df.age=='chick'].bird)),
 'n_recording_dates':int(df.date.nunique()),'date_range':[df.date.min(),df.date.max()],'odd_dates':df[df.date.str.len()!=6].file.tolist(),
 'n_bird_date_sessions':int(df.groupby(['bird','date']).ngroups),
}
ct=[]
for c,g in df.groupby('code'):
    ct.append(dict(code=c,meaning=MEAN[c],n_files=len(g),n_unique_audio=int(g.audio_md5.nunique()),n_adult=int((g.age=='adult').sum()),n_chick=int((g.age=='chick').sum()),
      n_birds=int(g[~g.unknown_bird].bird.nunique()),n_seq=int(g.is_seq.sum()),median_dur_s=round(g.dur.median(),3),raw_spellings=sorted(g.vt_raw.unique())))
S['call_type_table']=ct
pb=df[~df.unknown_bird].groupby(['bird','code']).size().unstack(fill_value=0)
S['clips_per_bird_x_calltype']=pb.to_dict(orient='index')
S['clips_per_bird_x_calltype_stats']={c:q(pb[c][pb[c]>0]) for c in pb.columns}
S['subtypes']=df[df.subtype!=''].groupby('subtype').size().to_dict()
S['cut_files']=int(df.cut.sum())
json.dump(S,open(OUT+'summary.json','w'),indent=1,default=int)
# markdown
L=['# Zebra finch vocalization library (Elie & Theunissen) - summary','',S['source'],'',
f"- Files: {len(df)} (adult {S['n_files_by_age']['adult']}, chick {S['n_files_by_age']['chick']}); all decode; {len(dup)} exact-duplicate audio pairs -> {len(dfu)} unique clips",
f"- Format: {S['sample_rates']} Hz, channels {S['channels']}, PCM_16. {S['stereo_note']}",
f"- Duration (s): "+', '.join(f'{k}={v}' for k,v in S['duration_s_all'].items()),
f"- Birds: {S['n_birds_known_ids']} known IDs after normalisation (adult {S['birds_by_age'].get('adult')}, chick {S['birds_by_age'].get('chick')}) + 'Unknown*' IDs; raw ID strings {S['n_birds_raw_ids']}",
f"- Dates: {S['n_recording_dates']} ({S['date_range'][0]}..{S['date_range'][1]}), bird-date sessions {S['n_bird_date_sessions']}",'',
'## Call types','','|code|meaning|files|unique|adult|chick|birds|seq files|median dur s|raw spellings|','|-|-|-|-|-|-|-|-|-|-|']
for r in ct: L.append(f"|{r['code']}|{r['meaning']}|{r['n_files']}|{r['n_unique_audio']}|{r['n_adult']}|{r['n_chick']}|{r['n_birds']}|{r['n_seq']}|{r['median_dur_s']}|{', '.join(r['raw_spellings'])}|")
L+=['','## Duration by age / seq','']+[f"- {k}: {v}" for k,v in {**S['duration_s_by_age'],**S['duration_s_seq_vs_single']}.items()]
L+=['','## Clips per (bird, call type) (known birds only)','',pb.to_markdown() if hasattr(pb,'to_markdown') and False else '```\n'+pb.to_string()+'\n```']
L+=['','## Duplicates','']+[f"- {p}" for p in dup]
open(OUT+'summary.md','w').write('\n'.join(L))
print(json.dumps({k:S[k] for k in ['n_files','duration_s_all','duration_s_by_age','duration_s_seq_vs_single','n_birds_known_ids','birds_by_age','birds_in_both_ages','n_recording_dates','date_range','odd_dates','n_bird_date_sessions','subtypes','cut_files','exact_duplicate_audio_pairs','clips_per_bird_x_calltype_stats']},indent=0,default=int))
for r in ct: print(r)
print(pb.to_string())
print(dup[:48])

# ---- notes / pitfalls (appended) ----
song_birds=sorted(df[(df.code=='So')&~df.unknown_bird].bird.unique())
NOTES={'sex':'Not encoded in file names; PDF says adult sex is known but gives no table. Inference only: zebra-finch song is male-only, so the %d birds with Song files are male; Unknown00F/Unknown01F suffix may mean female (unconfirmed).'%len(song_birds),
 'male_by_song':song_birds,
 'naming_pitfalls':['Separator "_" instead of "-" before VT (GraLbl0457, GreRas2400 files)','7-digit date 1108201 (GreOra1817, 3 files)',
   'Bird ID case variant HPiHPi4748 vs HpiHpi4748 (same bird, merged)','Bird IDs not 10 chars: Unknown, Unknown000, Unknown00F, Unknown01F; "dd" suffix IDs (BluRas07dd, ...)',
   'VT spelling variants per type (see raw_spellings); 2013 recordings (GreGre2522/6364 ...) use 2-letter codes Ag/Te/Wh/Ne/So',
   'Rendition suffixes: a/b/c letters, "cut", "_01" sub-segments of one sequence -> several files derive from one recording',
   'WhiCNestC: one file with mixed Whine+Nest label (counted as Wh)'],
 'duplicates':'48 exact-duplicate audio pairs: 28 juvenile files (Beggseq/LTC of 6 chicks) are present in BOTH zips (the adult zip holds 25 Be + 16 LT files from these chicks, so they are chick calls), 15 Unknown_ vs Unknown000_ copies, 2 Unknown00F vs Unknown01F, and 3 within-bird pairs incl. one cross-label conflict HPiHPi4748 NestC-36 == WhineC-08',
 'seq':'"seq" in VT marks sequences: all Begging files (274) plus 183 Nest and 10 Whine; seq median 0.65 s vs single-call median 0.13 s'}
S['notes']=NOTES; json.dump(S,open(OUT+'summary.json','w'),indent=1,default=int)
open(OUT+'summary.md','a').write('\n\n## Notes / pitfalls\n\n'+'\n'.join(f'- **{k}**: {v}' for k,v in NOTES.items()))
