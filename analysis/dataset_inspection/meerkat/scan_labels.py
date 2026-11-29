# Full pass over every lbl/08000Hz/*.h5 in the MeerKAT zip (in-stream, 32 processes, own ZipFile handle each).
import os
import zipfile, io, h5py, pickle, numpy as np, pandas as pd, multiprocessing as mp, sys
ZIP=os.path.expanduser('~/datasets/')+'meerkat/MeerKAT_10s_2024-06-12.zip'
OUT=os.path.dirname(os.path.abspath(__file__))+'/'  # outputs live next to this script
def work(names):
    z=zipfile.ZipFile(ZIP); ev=[]; cl=[]
    for n in names:
        cid=n.rsplit('/',1)[1][:-3]
        try:
            f=h5py.File(io.BytesIO(z.read(n)),'r')
            keys=tuple(sorted(f.keys())); attrs=tuple(sorted(f.attrs.keys()))
            d={k:f[k][()] for k in keys}
            ne=len(d.get('lbl',[]))
            cl.append(dict(id=cid,n_events=ne,keys='|'.join(keys),attrs='|'.join(attrs),dtype_lbl=str(f['lbl'].dtype) if 'lbl' in f else '',err=''))
            for i in range(ne):
                lb=d['lbl'][i]; lb=lb.decode() if isinstance(lb,bytes) else str(lb)
                ev.append(dict(id=cid,lbl=lb,lbl_cat=int(d['lbl_cat'][i]),foc=int(d['foc'][i]),
                  t0=float(d['start_time_lbl'][i]),t1=float(d['end_time_lbl'][i]),f0=int(d['start_frame_lbl'][i]),f1=int(d['end_frame_lbl'][i])))
        except Exception as e:
            cl.append(dict(id=cid,n_events=-1,keys='',attrs='',dtype_lbl='',err=repr(e)))
    return ev,cl
if __name__=='__main__':
    nl=pickle.load(open(OUT+'namelist.pkl','rb'))
    h=[n for n,s in nl if n.endswith('.h5')]
    chunks=[h[i:i+2000] for i in range(0,len(h),2000)]
    EV=[];CL=[]
    with mp.Pool(32) as p:
        for k,(e,c) in enumerate(p.imap_unordered(work,chunks)):
            EV+=e;CL+=c
            if k%20==0: print(k,len(chunks),flush=True)
    pd.DataFrame(EV).to_parquet(OUT+'events.parquet'); pd.DataFrame(CL).to_parquet(OUT+'clips.parquet')
    print('done',len(CL),len(EV))
