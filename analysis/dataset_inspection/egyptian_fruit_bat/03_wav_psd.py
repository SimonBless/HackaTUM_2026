import zipfile, os, json, io, struct, numpy as np, pandas as pd, soundfile as sf, csv
from scipy.signal import welch
from concurrent.futures import ProcessPoolExecutor
R=os.path.expanduser('~/datasets/egyptian_fruit_bat/raw'); D=os.path.dirname(os.path.abspath(__file__))
fi=pd.read_parquet(D+'/fileinfo_parsed.parquet')
segs={}
with open(R+'/FileInfo.csv') as f:
    rd=csv.reader(f); next(rd)
    for r in rd: segs[int(r[0])]=[int(x) for x in r[6:] if x.strip()]
# all member sizes
sizes={}
for folder in sorted(fi.folder.unique()):
    with zipfile.ZipFile(f'{R}/{folder}.zip') as z:
        for i in z.infolist(): sizes[(folder,i.filename)]=i.file_size
fi['zsize']=[sizes.get((a,b),-1) for a,b in zip(fi.folder,fi.name)]
missing=int((fi.zsize<0).sum())
def parse_hdr(b):
    assert b[:4]==b'RIFF' and b[8:12]==b'WAVE'
    p=12; out={}
    while p+8<=len(b):
        cid=b[p:p+4]; sz=struct.unpack('<I',b[p+4:p+8])[0]
        if cid==b'fmt ':
            fmt,ch,sr,br,ba,bits=struct.unpack('<HHIIHH',b[p+8:p+24]); out.update(fmt=fmt,ch=ch,sr=sr,bits=bits)
        elif cid==b'data':
            out.update(data_bytes=sz,data_offset=p+8); break
        else: out.setdefault('other_chunks',[]).append(cid.decode('latin1'))
        p+=8+sz+(sz&1)
    return out
def hdr_job(args):
    folder,items=args; res=[]
    with zipfile.ZipFile(f'{R}/{folder}.zip') as z:
        for fid,name in items:
            with z.open(name) as f: b=f.read(4096)
            h=parse_hdr(b); h['FileID']=fid; res.append(h)
    return res
def psd_job(args):
    folder,items=args; res=[]
    with zipfile.ZipFile(f'{R}/{folder}.zip') as z:
        for fid,name,s0,s1 in items:
            x,sr=sf.read(io.BytesIO(z.read(name)),dtype='float32')
            if x.ndim>1: x=x[:,0]
            s=segs[fid]; mask=np.zeros(len(x),bool)
            for i in range(0,len(s),2): mask[max(s[i]-1,0):min(s[i+1],len(x))]=True
            sec=np.zeros(len(x),bool); sec[max(s0-1,0):min(s1,len(x))]=True
            v=x[mask&sec]; n=x[~mask]
            def frac(sig):
                if len(sig)<2048: return None
                f,P=welch(sig-sig.mean(),fs=sr,nperseg=2048)
                tot=P[f>=200].sum()
                return {k:float(P[f>=k].sum()/tot) for k in (1000,2000,4000,8000,16000,24000,40000,60000)} | {'peak_hz':float(f[np.argmax(P*(f>=200))]),'power':float(tot)}
            res.append(dict(FileID=fid,voiced=frac(v),unvoiced=frac(n),sr=sr,len=len(x)))
    return res
rng=np.random.default_rng(0)
samp=fi.sample(2000,random_state=0)
jobs=[(fo,list(zip(g.FileID,g.name))) for fo,g in samp.groupby('folder')]
with ProcessPoolExecutor(30) as ex: H=[h for r in ex.map(hdr_job,jobs) for h in r]
H=pd.DataFrame(H).merge(fi[['FileID','zsize','last_end']],on='FileID')
H['dur_s']=H.data_bytes/(H.sr*H.ch*H.bits/8)
H['hdr_bytes']=H.zsize-H.data_bytes
H['last_end_le_len']=H.last_end<=H.data_bytes/(H.ch*H.bits/8)
out=dict(header_sample_n=len(H),missing_members=missing,
  sr=H.sr.value_counts().to_dict(),ch=H.ch.value_counts().to_dict(),bits=H.bits.value_counts().to_dict(),fmt=H.fmt.value_counts().to_dict(),
  hdr_bytes=H.hdr_bytes.value_counts().to_dict(),other_chunks=H.other_chunks.astype(str).value_counts().to_dict() if 'other_chunks' in H else {},
  voice_end_within_file=int(H.last_end_le_len.sum()),
  dur_sample_s=H.dur_s.describe(percentiles=[.05,.5,.95]).to_dict())
# all-file durations from member size, assuming constant header
hb=int(H.hdr_bytes.mode()[0]); bps=int(H.bits.mode()[0])//8*int(H.ch.mode()[0]); sr0=int(H.sr.mode()[0])
fi['dur_s']=(fi.zsize-hb)/bps/sr0
a=pd.read_csv(R+'/Annotations.csv'); ann=set(a.FileID)
def dist(x): return dict(n=int(len(x)),min=float(x.min()),p5=float(x.quantile(.05)),median=float(x.median()),mean=float(x.mean()),p95=float(x.quantile(.95)),max=float(x.max()),total_hours=float(x.sum()/3600))
out['file_dur_all_from_zipsize']=dist(fi.dur_s); out['file_dur_annotated_from_zipsize']=dist(fi[fi.FileID.isin(ann)].dur_s)
out['assumed']=dict(header_bytes=hb,bytes_per_frame=bps,sr=sr0)
out['total_uncompressed_GB']=float(fi.zsize.sum()/1e9)
m=a.merge(fi[['FileID','dur_s']],on='FileID'); m['endlen']=m['End sample']/sr0
out['ann_end_vs_filelen_s']=dict(diff=dist(m.dur_s-m.endlen),end_eq_len_within_1ms=int((abs(m.dur_s-m.endlen)<1e-3).sum()),full_file=int(((m['Start sample']==1)&(abs(m.dur_s-m.endlen)<1e-3)).sum()))
out['files_le1s_all']=int((fi.dur_s<=1).sum()); out['files_le1s_annot']=int((fi[fi.FileID.isin(ann)].dur_s<=1).sum())
fi[['FileID','dur_s']].to_parquet(D+'/file_durations.parquet')
# PSD on 300 annotated sections
asamp=a.sample(300,random_state=1).merge(fi[['FileID','folder','name']],on='FileID')
jobs=[(fo,list(zip(g.FileID,g.name,g['Start sample'],g['End sample']))) for fo,g in asamp.groupby('folder')]
with ProcessPoolExecutor(30) as ex: P=[p for r in ex.map(psd_job,jobs) for p in r]
def agg(key):
    rows=[p[key] for p in P if p[key]]
    df=pd.DataFrame(rows)
    return dict(n=len(df),**{f'frac_above_{k}Hz':dict(median=float(df[k].median()),mean=float(df[k].mean()),p10=float(df[k].quantile(.1)),p90=float(df[k].quantile(.9))) for k in (1000,2000,4000,8000,16000,24000,40000,60000)},
                peak_hz=dict(median=float(df.peak_hz.median()),p10=float(df.peak_hz.quantile(.1)),p90=float(df.peak_hz.quantile(.9))))
out['psd_voiced']=agg('voiced'); out['psd_unvoiced_same_files']=agg('unvoiced')
out['psd_note']='Welch nperseg=2048 at file SR; energy normalised to total power above 200 Hz; voiced = FileInfo voice segments intersected with annotation section; unvoiced = remaining samples of the same file (background reference).'
json.dump(out,open(D+'/wav_psd.json','w'),indent=1,default=str)
print(json.dumps(out,indent=1,default=str))
