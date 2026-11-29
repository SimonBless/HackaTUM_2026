# Summarise events.parquet / clips.parquet (full pass of all 384,592 label files) + wav_check.json.
import os
import pandas as pd, numpy as np, json
OUT=os.path.dirname(os.path.abspath(__file__))+'/'  # outputs live next to this script
c=pd.read_parquet(OUT+'clips.parquet'); e=pd.read_parquet(OUT+'events.parquet'); W=json.load(open(OUT+'wav_check.json'))
e['d']=e.t1-e.t0
MEAN={'cc':'close call','sn':'short note','ld':'lead call','mo':'move call','agg':'aggression call','al':'alarm call',
'soc':'social call','synch':'synch marker (presumed recording-synchronisation signal, ~1.3 s, 99.7% focal; not a meerkat call type - verify in paper)','beep':'beep (presumed technical synchronisation beep, co-occurs with synch; not a meerkat call)',
'oth':'other / unclassified meerkat call','eating':'eating sound'}
# overlap analysis within clips
e=e.sort_values(['id','t0']).reset_index(drop=True)
ov_any=np.zeros(len(e),bool); ov_foc=np.zeros(len(e),bool); ov_other=np.zeros(len(e),bool); ov_same=np.zeros(len(e),bool); exact_dup=np.zeros(len(e),bool)
ctx_other=np.zeros(len(e),bool)  # another-class event inside the 1 s window centred on the event
for cid,g in e.groupby('id',sort=False):
    if len(g)<2: continue
    idx=g.index.values; t0=g.t0.values; t1=g.t1.values; lb=g.lbl.values
    for a in range(len(g)):
        o=(t0<t1[a])&(t1>t0[a]); o[a]=False
        ov_any[idx[a]]=o.any(); ov_other[idx[a]]=(o&(lb!=lb[a])).any(); ov_same[idx[a]]=(o&(lb==lb[a])).any(); ov_foc[idx[a]]=(o&(g.foc.values!=g.foc.values[a])).any()
        exact_dup[idx[a]]=((t0==t0[a])&(t1==t1[a])&(lb==lb[a])&(np.arange(len(g))!=a)).any()
        m=(t0[a]+t1[a])/2; w0,w1=m-.5,m+.5
        ctx_other[idx[a]]=(((t0<w1)&(t1>w0))&(lb!=lb[a])).any()
e['ov_any']=ov_any; e['ov_other']=ov_other; e['ov_same']=ov_same; e['exact_dup']=exact_dup; e['ctx_other_1s']=ctx_other
e['truncated']=(e.t0<=0.001)|(e.t1>=9.999)
mid=(e.t0+e.t1)/2; e['win_fits']=(mid-.5>=0)&(mid+.5<=10)
e['usable_1s']=(e.d<=1)&~e.truncated&e.win_fits
e['usable_1s_clean']=e.usable_1s&~e.ctx_other_1s
e.to_parquet(OUT+'events_annotated.parquet')
def q(s): return {k:round(float(v),4) for k,v in dict(n=len(s),min=s.min(),p5=s.quantile(.05),median=s.median(),mean=s.mean(),p95=s.quantile(.95),max=s.max()).items()}
rows=[]
for l,g in e.groupby('lbl'):
    rows.append(dict(lbl=l,lbl_cat=int(g.lbl_cat.iloc[0]),meaning=MEAN.get(l,''),n_events=len(g),pct_events=round(100*len(g)/len(e),2),n_clips=int(g.id.nunique()),
      n_focal=int((g.foc==1).sum()),n_nonfocal=int((g.foc==0).sum()),dur_s=q(g.d),n_le_1s=int((g.d<=1).sum()),n_gt_1s=int((g.d>1).sum()),
      n_truncated=int(g.truncated.sum()),n_overlap_any=int(g.ov_any.sum()),n_overlap_otherclass=int(g.ov_other.sum()),
      usable_1s=int(g.usable_1s.sum()),usable_1s_clean=int(g.usable_1s_clean.sum()),usable_1s_clean_focal=int((g.usable_1s_clean&(g.foc==1)).sum())))
rows.sort(key=lambda r:-r['n_events'])
labelled=c[c.n_events>0]
cls_per_clip=e.groupby('id').lbl.nunique()
S=dict(source='full pass over all 384,592 lbl/*.h5 files (measured); WAV header check on random sample n=2000 (seed 0) plus zip member sizes for all WAVs',
 docs_in_zip='none (zip only contains wav/08000Hz/*.wav and lbl/08000Hz/*.h5; no README/metadata, no individual/session/date info; ids are random 32-char strings)',
 h5_schema={'lbl':'event label string (bytes/object); float64 empty array when clip has no events','lbl_cat':'int64 class index (0..10), 1:1 with lbl',
   'foc':'int64 1=focal (collar-wearing animal), 0=non-focal (nearby group member)','start_time_lbl/end_time_lbl':'float64 seconds within 10 s clip',
   'start_frame_lbl/end_frame_lbl':'int64 sample index at 8 kHz (=time*8000)','attrs':'none'},
 n_clips=len(c),n_clips_with_events=int(len(labelled)),pct_clips_with_events=round(100*len(labelled)/len(c),2),n_events=len(e),
 total_audio_hours=round(len(c)*10/3600,2),labelled_clip_hours=round(len(labelled)*10/3600,2),total_event_seconds=round(e.d.sum(),1),
 wav=W,wav_bitdepth_all_files_from_zip_sizes={'PCM_16 (160044 B)':W['wav_size_value_counts_top'].get('160044'),'PCM_24 (240044 B)':W['wav_size_value_counts_top'].get('240044')},
 events_per_clip_all=c.n_events.value_counts().sort_index().to_dict(),events_per_labelled_clip=q(labelled.n_events),
 classes_per_labelled_clip=cls_per_clip.value_counts().sort_index().to_dict(),
 focal=e.foc.value_counts().to_dict(),event_duration_all=q(e.d),
 overlap=dict(events_overlapping_any=int(e.ov_any.sum()),events_overlapping_other_class=int(e.ov_other.sum()),events_overlapping_same_class=int(e.ov_same.sum()),exact_duplicate_events=int(e.exact_dup.sum()),
   events_overlapping_event_of_other_focal_status=int(ov_foc.sum()) ),
 truncated_at_clip_boundary=int(e.truncated.sum()),
 class_table=rows,
 n_classes=len(rows),classes_ge_100_events=sum(r['n_events']>=100 for r in rows),classes_ge_1000_events=sum(r['n_events']>=1000 for r in rows),
 classes_ge_1000_usable_clean=sum(r['usable_1s_clean']>=1000 for r in rows),
 pair_cooccurrence_clips=e.groupby('id').lbl.apply(lambda s:tuple(sorted(set(s)))).value_counts().head(25).apply(int).rename(index=lambda t:'+'.join(t)).to_dict())
json.dump(S,open(OUT+'summary.json','w'),indent=1,default=int)
L=['# MeerKAT (animal2vec) 10 s / 8 kHz release 2024-06-12 - summary','',S['source'],'',
f"- Clips: {S['n_clips']} ({S['total_audio_hours']} h); with >=1 event: {S['n_clips_with_events']} ({S['pct_clips_with_events']}%, {S['labelled_clip_hours']} h); events: {S['n_events']} ({S['total_event_seconds']} s of labelled sound)",
f"- WAV: sample n=2000 all 8000 Hz, mono, 80000 frames (10.0 s), 0 errors; zip sizes for ALL wavs: 160044 B x {W['wav_size_value_counts_top'].get('160044')} (PCM_16), 240044 B x {W['wav_size_value_counts_top'].get('240044')} (PCM_24) -> all 10 s mono 8 kHz, mixed bit depth",
f"- Docs: {S['docs_in_zip']}",'- h5 keys: '+'; '.join(f'{k}: {v}' for k,v in S['h5_schema'].items()),
f"- Focal: {S['focal']}",f"- Events per labelled clip: {S['events_per_labelled_clip']}",f"- Classes per labelled clip: {S['classes_per_labelled_clip']}",
f"- Overlap: {S['overlap']}; truncated at clip edge: {S['truncated_at_clip_boundary']}",'',
'## Classes','','|lbl|cat|meaning|events|%|clips|focal|non-focal|dur median s|dur p5-p95 s|max s|<=1s|>1s|truncated|overlap other cls|usable 1s|usable 1s clean|clean & focal|','|'+'-|'*18]
for r in rows:
    d=r['dur_s']; L.append(f"|{r['lbl']}|{r['lbl_cat']}|{r['meaning']}|{r['n_events']}|{r['pct_events']}|{r['n_clips']}|{r['n_focal']}|{r['n_nonfocal']}|{d['median']}|{d['p5']}-{d['p95']}|{d['max']}|{r['n_le_1s']}|{r['n_gt_1s']}|{r['n_truncated']}|{r['n_overlap_otherclass']}|{r['usable_1s']}|{r['usable_1s_clean']}|{r['usable_1s_clean_focal']}|")
L+=['','usable 1s = duration <=1 s, not touching clip edge, 1 s window centred on event fits in clip; clean = additionally no other-class event inside that 1 s window.','',
'## Most common label sets per clip','']+[f"- {k}: {v}" for k,v in S['pair_cooccurrence_clips'].items()]
open(OUT+'summary.md','w').write('\n'.join(L))
print('\n'.join(L))
