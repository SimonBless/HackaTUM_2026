import csv, os, json, numpy as np, pandas as pd, sys
R=os.path.expanduser('~/datasets/egyptian_fruit_bat/raw'); D=os.path.dirname(os.path.abspath(__file__))
SR=250000
rows=[]
with open(R+'/FileInfo.csv') as f:
    rd=csv.reader(f); hdr=next(rd)
    for r in rd:
        segs=[int(x) for x in r[6:] if x.strip()!='']
        assert len(segs)%2==0, r[:6]
        rows.append(dict(FileID=int(r[0]),Treatment=int(r[1]),name=r[2],folder=r[3],channel=r[4],time=r[5],
                         nseg=len(segs)//2,segs=segs))
fi=pd.DataFrame(rows)
fi['voiced_samples']=fi.segs.apply(lambda s: sum(s[i+1]-s[i] for i in range(0,len(s),2)))
fi['span_samples']=fi.segs.apply(lambda s: (s[-1]-s[0]) if s else 0)
fi['first_start']=fi.segs.apply(lambda s: s[0] if s else np.nan)
fi['last_end']=fi.segs.apply(lambda s: s[-1] if s else np.nan)
segd=np.array([s[i+1]-s[i] for s in fi.segs for i in range(0,len(s),2)])/SR
gaps=np.array([s[i+2]-s[i+1] for s in fi.segs for i in range(1,len(s)-2,2)])/SR
fi.drop(columns='segs').to_parquet(D+'/fileinfo_parsed.parquet')
a=pd.read_csv(R+'/Annotations.csv')
out={}
def dist(x):
    x=np.asarray(x,float); x=x[~np.isnan(x)]
    return dict(n=int(len(x)),min=float(x.min()),p5=float(np.percentile(x,5)),median=float(np.median(x)),mean=float(x.mean()),
                p95=float(np.percentile(x,95)),max=float(x.max()),total_hours=float(x.sum()/3600))
out['fileinfo']=dict(rows=len(fi),distinct_FileID=int(fi.FileID.nunique()),header=hdr[:10],
    treatments=int(fi.Treatment.nunique()),files_per_treatment=fi.Treatment.value_counts().sort_index().to_dict(),
    channels=fi.channel.value_counts().sort_index().to_dict(),
    date_min=fi.time.min(),date_max=fi.time.max(),files_per_folder=fi.folder.value_counts().sort_index().to_dict(),
    nseg_counts=fi.nseg.value_counts().sort_index().to_dict(),
    treatment_dates={int(k):[g.time.min(),g.time.max()] for k,g in fi.groupby('Treatment')},
    treatment_channels={int(k):g.channel.value_counts().to_dict() for k,g in fi.groupby('Treatment')})
out['durations_all_files']=dict(voiced_per_file_s=dist(fi.voiced_samples/SR),first_start_to_last_end_s=dist(fi.span_samples/SR),
    per_segment_s=dist(segd),gap_between_segments_s=dist(gaps),last_end_sample_s=dist(fi.last_end/SR))
ann_ids=set(a.FileID)
fa=fi[fi.FileID.isin(ann_ids)]
out['durations_annotated_files']=dict(n_files=len(fa),voiced_per_file_s=dist(fa.voiced_samples/SR),
    first_start_to_last_end_s=dist(fa.span_samples/SR),
    per_segment_s=dist(np.array([s[i+1]-s[i] for s in fi[fi.FileID.isin(ann_ids)].segs if False for i in []]+[0])) if False else None)
# per-segment for annotated files
fa_segs=[s for s in [r for r in rows if r['FileID'] in ann_ids]]
segA=np.array([s['segs'][i+1]-s['segs'][i] for s in fa_segs for i in range(0,len(s['segs']),2)])/SR
out['durations_annotated_files']['per_segment_s']=dist(segA)
out['durations_annotated_files']['nseg_counts']=fa.nseg.value_counts().sort_index().to_dict()
# annotation section durations
a['ann_dur_s']=(a['End sample']-a['Start sample'])/SR
out['annotations']=dict(columns=list(a.columns),rows=len(a),distinct_FileID=int(a.FileID.nunique()),
    rows_per_FileID=a.FileID.value_counts().value_counts().sort_index().to_dict(),
    FileIDs_missing_in_FileInfo=int(len(ann_ids-set(fi.FileID))),
    annotation_section_s=dist(a.ann_dur_s),start_sample_eq1=int((a['Start sample']==1).sum()))
for c in a.columns[1:8]:
    out['annotations'][f'vocab_{c}']={int(k):int(v) for k,v in a[c].value_counts().sort_index().items()}
e=a.Emitter; ad=a.Addressee
out['annotations']['emitter_summary']=dict(zero=int((e==0).sum()),negative=int((e<0).sum()),positive=int((e>0).sum()),
    distinct_positive=int(e[e>0].nunique()),distinct_abs_nonzero=int(e[e!=0].abs().nunique()))
out['annotations']['addressee_summary']=dict(zero=int((ad==0).sum()),negative=int((ad<0).sum()),positive=int((ad>0).sum()),
    distinct_positive=int(ad[ad>0].nunique()))
out['annotations']['emitter_and_addressee_both_known_positive']=int(((e>0)&(ad>0)).sum())
out['annotations']['emitter_positive_counts']={int(k):int(v) for k,v in e[e>0].value_counts().items()}
cc=a.Context.value_counts()
out['annotations']['contexts_ge100']=int((cc>=100).sum()); out['annotations']['contexts_ge1000']=int((cc>=1000).sum())
# distinct files per context
fc=a.groupby('Context').FileID.nunique()
out['annotations']['files_per_context']=fc.to_dict()
out['annotations']['contexts_ge100_files']=int((fc>=100).sum()); out['annotations']['contexts_ge1000_files']=int((fc>=1000).sum())
# emitter-positive per context
out['annotations']['known_emitter_per_context']={int(k):int(v) for k,v in a[a.Emitter>0].Context.value_counts().sort_index().items()}
# context x emitter (positive), top
ct=pd.crosstab(a.Emitter.where(a.Emitter>0,'unk/±'),a.Context)
ct.to_csv(D+'/crosstab_emitter_x_context.csv')
# contexts per FileID multi-label?
cpf=a.groupby('FileID').Context.nunique()
out['annotations']['files_with_multiple_contexts']=int((cpf>1).sum())
# annotated duration vs fileinfo
m=a.merge(fi[['FileID','voiced_samples','span_samples','nseg','Treatment','last_end']],on='FileID')
m['voiced_s']=m.voiced_samples/SR
# voiced samples within annotation section: compute
def voiced_in(r):
    s=rowsd[r.FileID]['segs']; t=0
    for i in range(0,len(s),2):
        t+=max(0,min(s[i+1],r['End sample'])-max(s[i],r['Start sample']))
    return t
rowsd={r['FileID']:r for r in rows}
m['voiced_in_ann_s']=m.apply(voiced_in,axis=1)/SR
out['annotations']['voiced_within_annotation_s']=dist(m.voiced_in_ann_s)
out['annotations']['ann_voiced_le1s']=int((m.voiced_in_ann_s<=1).sum()); out['annotations']['ann_voiced_gt1s']=int((m.voiced_in_ann_s>1).sum())
out['annotations']['ann_section_le1s']=int((m.ann_dur_s<=1).sum())
out['segments_annotated_le1s']=int((segA<=1).sum()); out['segments_annotated_gt1s']=int((segA>1).sum())
out['segments_annotated_le0.5s']=int((segA<=0.5).sum())
out['annotations']['per_context_voiced_in_ann_s']={int(k):dict(n=len(g),median=float(g.median()),mean=float(g.mean()),total_h=float(g.sum()/3600)) for k,g in m.groupby('Context').voiced_in_ann_s}
out['annotations']['treatment_of_annotated']={int(k):int(v) for k,v in m.Treatment.value_counts().sort_index().items()}
out['annotations']['context_x_treatment']=pd.crosstab(m.Context,m.Treatment).to_dict()
m.to_parquet(D+'/annotations_merged.parquet')
json.dump(out,open(D+'/tables.json','w'),indent=1,default=str)
print(json.dumps(out,indent=1,default=str)[:20000])
print(ct.loc[:, :].sum(1).sort_values(ascending=False).head(5))
