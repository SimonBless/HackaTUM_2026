import os
import zipfile, io, re, json, collections, soundfile as sf, numpy as np, sys
RAW=os.path.expanduser('~/datasets/')+'zebra_finch/raw/'
OUT=os.path.dirname(os.path.abspath(__file__))+'/'  # outputs live next to this script
rx=re.compile(r'^([A-Za-z]{6}\d{4})_(\d{6})-([A-Za-z]+)-(\d+)\.wav$')
rows=[];bad=[]
for age,zn in [('adult','AdultVocalizations.zip'),('chick','ChickVocalizations.zip')]:
    z=zipfile.ZipFile(RAW+zn)
    for info in z.infolist():
        n=info.filename
        if info.is_dir(): continue
        base=n.split('/')[-1]
        r={'file':n,'age':age,'bytes':info.file_size}
        try:
            with z.open(n) as f:
                i=sf.info(io.BytesIO(f.read()))
            r.update(sr=i.samplerate,ch=i.channels,frames=i.frames,dur=i.frames/i.samplerate,subtype=i.subtype)
        except Exception as e:
            r['err']=repr(e); bad.append(n)
        m=rx.match(base)
        if m:
            r.update(bird=m[1],date=m[2],vt=m[3],code=m[3][:2],rend=int(m[4]))
        else:
            r['nameparse_fail']=True
        rows.append(r)
import pandas as pd
df=pd.DataFrame(rows); df.to_csv(OUT+'files.csv',index=False)
print(len(df), 'audio fails',len(bad), 'name fails', df.get('nameparse_fail',pd.Series()).sum())
print(df[df.get('nameparse_fail',False)==True].file.tolist())
print(df.groupby(['sr','ch','subtype']).size())
