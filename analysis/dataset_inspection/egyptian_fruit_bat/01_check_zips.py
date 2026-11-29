import zipfile, glob, os, json, sys
from concurrent.futures import ThreadPoolExecutor
R=os.path.expanduser('~/datasets/egyptian_fruit_bat/raw')
def chk(p):
    try:
        with zipfile.ZipFile(p) as z:
            il=z.infolist()
            methods=sorted({i.compress_type for i in il})
            wav=[i for i in il if i.filename.upper().endswith('.WAV')]
            # test read of first and last member
            ok=True
            for i in (wav[0],wav[-1]):
                with z.open(i) as f: b=f.read(); ok &= len(b)==i.file_size
            return dict(zip=os.path.basename(p),ok=True,entries=len(il),wav=len(wav),methods=methods,
                        uncompressed_GB=sum(i.file_size for i in il)/1e9,compressed_GB=os.path.getsize(p)/1e9,
                        first_last_read_ok=ok,dirs=sorted({os.path.dirname(i.filename) for i in il})[:5],
                        names=[i.filename for i in wav])
    except Exception as e:
        return dict(zip=os.path.basename(p),ok=False,error=repr(e))
ps=sorted(glob.glob(R+'/files*.zip'))
with ThreadPoolExecutor(16) as ex: res=list(ex.map(chk,ps))
json.dump(res,open(sys.argv[1],'w'))
for r in res: print({k:v for k,v in r.items() if k!='names'})
print('total wav',sum(r.get('wav',0) for r in res))
