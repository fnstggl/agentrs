"""Independent batched arithmetic plus a second implementation of the same trial tape."""
from collections import Counter
from pathlib import Path
import ctypes as ct
import sys
import numpy as np
if __package__:
    from . import meter as m,deployment as d
else:
    import meter as m,deployment as d

check=m.check
FIELDS=('proposals','inert','fits','blocks','moves','local','improvements')


def open_library(path):
    lib=ct.CDLL(str(Path(path).resolve()))
    i,p=ct.c_int,ct.c_void_p
    lib.price_batch.argtypes=[p,i,p,i,i,p]
    lib.anneal.argtypes=[p,p,i,i,i,i,i,p,p,p]
    lib.price_batch.restype=lib.anneal.restype=None
    return lib


def pack(words):
    z=np.zeros((len(words),25),np.int32)
    for j,line in enumerate(words):
        check(m.legal(line),'word')
        z[j,0]=len(line)
        z[j,1:len(line)+1]=line
    return z


def table(lib,rows,words,law):
    check(rows.ndim==2 and rows.shape[1]==36 and law in m.LAWS[3:] and
          rows.dtype==np.uint8 and rows.max()<6,'batch')
    data=pack(words)
    rows=np.ascontiguousarray(rows)
    answer=np.empty((len(words),len(rows)),np.int32)
    lib.price_batch(rows.ctypes.data,len(rows),data.ctypes.data,len(words),1+(law=='Trend'),
                    answer.ctypes.data)
    return answer


def verify(lib,x,y,k,work,active=False):
    chains,steps,limit=(20,1536,1) if active else (32,8192,4)
    n=len(x)
    check(4<=n<=32 and len(y)==n and k in m.LAWS[3:],'annealing')
    packed=pack(x)
    data=np.array(y,float)
    z=np.zeros((chains,4,68),np.int32)
    scores=np.zeros((chains,4),float)
    cost=np.zeros(7,np.int64)
    lib.anneal(packed.ctypes.data,data.ctypes.data,n,1+(k=='Trend'),chains,steps,limit,
               z.ctypes.data,scores.ctypes.data,cost.ctypes.data)
    check(work['sha']==m.sha(z.tobytes()),'raw assignments')
    check(work['values']==m.sha(scores.tobytes()),'raw losses')
    check(work['starts']==chains and work['seed']==556219+n and
          [work[field] for field in FIELDS]==cost.tolist(),'measured work')
    if not active:
        for j,p in enumerate(work['retain']):
            all_groups=[d.folded(v.tolist()) for v in z[:,j,:36]]
            i=int(scores[:,j].argmin())
            check(p['index']==i and p['v']==all_groups[i] and p['loss']==scores[i,j] and
                  p['unique']==len(set(map(tuple,all_groups))),'winner')
    return z,scores,dict(zip(FIELDS,cost.tolist()))


def verify_samples(root,lib):
    out={}
    for buyer in d.BUYERS:
        rows=m.archive(root,'tapes',buyer)
        fits=m.archive(root,'search',buyer)
        total=Counter()
        for row,f in zip(rows[:5],fits[:5],strict=True):
            x,y=m.evidence(row,buyer)
            for n in (16,32):
                for k in m.LAWS[3:]:
                    z,s,c=verify(lib,x[:n],y[:n],k,f['caps'][str(n)]['bill'][k])
                    for v,score in zip(z.reshape(-1,68),s.reshape(-1)):
                        raw=[m.bit_count(w,k,v[:36].tolist()) for w in x[:n]]
                        check(raw==v[36:36+n].tolist() and abs(d.loss(raw,y[:n])-score)<1e-7,
                              'saved stage')
                    total.update(c)
                    total.update(runs=1,snapshots=s.size)
        out[buyer]=dict(archives=[m.sha(rows),m.sha(fits)],group=min(m.GROUPS),work=total)
    return out


if __name__=='__main__':
    lib=open_library(sys.argv[1])
    base=Path(sys.argv[2]) if len(sys.argv)>2 else Path('bitcost')
    print(m.canonical(verify_samples(base,lib)).decode())
