# Random sample (seed 0, n=2000) of wav/08000Hz/*.wav: header check in-stream; also id pairing wav<->lbl for all entries.
import os
import zipfile, io, pickle, random, soundfile as sf, pandas as pd, numpy as np, json, multiprocessing as mp
ZIP=os.path.expanduser('~/datasets/')+'meerkat/MeerKAT_10s_2024-06-12.zip'
OUT=os.path.dirname(os.path.abspath(__file__))+'/'  # outputs live next to this script
def work(names):
    z=zipfile.ZipFile(ZIP); r=[]
    for n in names:
        try:
            x,sr=sf.read(io.BytesIO(z.read(n)),always_2d=True)
            i=sf.info(io.BytesIO(z.read(n)))
            r.append(dict(name=n,sr=sr,ch=x.shape[1],frames=x.shape[0],dur=x.shape[0]/sr,subtype=i.subtype,rms=float(np.sqrt((x**2).mean())),peak=float(np.abs(x).max())))
        except Exception as e: r.append(dict(name=n,err=repr(e)))
    return r
if __name__=='__main__':
    nl=pickle.load(open(OUT+'namelist.pkl','rb'))
    w=[n for n,s in nl if n.endswith('.wav')]; h=[n for n,s in nl if n.endswith('.h5')]
    wid={n.rsplit('/',1)[1][:-4] for n in w}; hid={n.rsplit('/',1)[1][:-3] for n in h}
    sizes=pd.Series([s for n,s in nl if n.endswith('.wav')])
    random.seed(0); samp=random.sample(w,2000)
    with mp.Pool(16) as p: R=sum(p.map(work,[samp[i::16] for i in range(16)]),[])
    df=pd.DataFrame(R); df.to_csv(OUT+'wav_sample.csv',index=False)
    res=dict(n_wav=len(w),n_h5=len(h),wav_without_lbl=len(wid-hid),lbl_without_wav=len(hid-wid),
      wav_file_size_bytes=sizes.describe().to_dict(),wav_size_value_counts_top=sizes.value_counts().head(5).to_dict(),
      sample_n=len(df),sr=df.sr.value_counts().to_dict(),ch=df.ch.value_counts().to_dict(),subtype=df.subtype.value_counts().to_dict(),
      dur=df.dur.describe().to_dict(),frames=df.frames.value_counts().head(5).to_dict(),errors=int(df.get('err',pd.Series(dtype=str)).notna().sum()),
      silent=int((df.peak==0).sum()))
    json.dump(res,open(OUT+'wav_check.json','w'),indent=1,default=str); print(json.dumps(res,indent=1,default=str))
