# Robust name parsing + audio content checks (stereo channel identity, duplicates) on every file.
import os
import zipfile, io, re, json, hashlib, soundfile as sf, numpy as np, pandas as pd
RAW=os.path.expanduser('~/datasets/')+'zebra_finch/raw/'
OUT=os.path.dirname(os.path.abspath(__file__))+'/'  # outputs live next to this script
def parse(base):
    stem=base[:-4]
    bird,rest=stem.split('_',1)
    m=re.match(r'(\d+)[-_](.*)$',rest)
    date,rest=m[1],m[2]
    parts=rest.split('-')
    if len(parts)==1:  # no hyphen before rendition
        mm=re.match(r'([A-Za-z]+)(.*)',parts[0]); vt,rend=mm[1],mm[2]
    else:
        vt=''.join(parts[:-1]); rend=parts[-1]
    return bird,date,vt,rend
rows=[]
for age,zn in [('adult','AdultVocalizations.zip'),('chick','ChickVocalizations.zip')]:
    z=zipfile.ZipFile(RAW+zn)
    for info in z.infolist():
        if info.is_dir(): continue
        b=z.read(info.filename)
        x,sr=sf.read(io.BytesIO(b),always_2d=True)
        bird,date,vt,rend=parse(info.filename.split('/')[-1])
        r=dict(file=info.filename,age=age,bird_raw=bird,date=date,vt_raw=vt,rend=rend,sr=sr,ch=x.shape[1],
               dur=x.shape[0]/sr,md5=hashlib.md5(b).hexdigest(),audio_md5=hashlib.md5(x.tobytes()).hexdigest(),
               peak=float(np.abs(x).max()))
        if x.shape[1]==2:
            r['ch_identical']=bool(np.array_equal(x[:,0],x[:,1]))
            r['ch1_rms']=float(np.sqrt((x[:,0]**2).mean())); r['ch2_rms']=float(np.sqrt((x[:,1]**2).mean()))
            r['ch_corr']=float(np.corrcoef(x[:,0],x[:,1])[0,1]) if x[:,0].std()>0 and x[:,1].std()>0 else np.nan
        rows.append(r)
df=pd.DataFrame(rows)
df.to_csv(OUT+'files_full.csv',index=False)
print(df.ch_identical.value_counts(dropna=False)); print(df.ch_corr.describe())
print(sorted(df.vt_raw.unique()))
print(df.date.str.len().value_counts())
print('dup audio groups', (df.audio_md5.duplicated(keep=False)).sum())
