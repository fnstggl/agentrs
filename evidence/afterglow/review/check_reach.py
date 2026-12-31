"""Check recipe exhaustion and every judge-only value for the one-step bank."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
from math import fsum
from collections import Counter,defaultdict
import json,os,time
import numpy as np
from afterglow.review import read_world as W,read_tape as T
from afterglow.review.read_machine import lower
try:
    from afterglow.review import read_pairs as P
except ImportError:
    import read_pairs as P

BUYERS=('plain','cover','single','active','rival')
require,sha=W.require,W.sha


@lru_cache
def native():
    c=C.CDLL(os.environ['AFTERGLOW_PROOF'])
    c.many.argtypes=[C.c_int]*3+[C.c_void_p]*3
    c.many.restype=None
    c.readback.argtypes=[C.c_int]+[C.c_void_p]*7
    c.readback.restype=None
    return c


def many(raw,words):
    x=np.ascontiguousarray(words,np.int32)
    m=np.ascontiguousarray(raw,np.int32)
    require(m.ndim==2 and m.shape[1]==86 and len(m)>0 and x.ndim==2 and x.min()>=0 and x.max()<8192)
    require(m.min()>=0 and m.max()<=4 and m[:,0].max()<=3)
    y=np.empty((len(m),x.size),np.int32)
    native().many(len(m),*x.shape,m.ctypes.data,x.ctypes.data,y.ctypes.data)
    return y


def bank(s):
    if s[0]<2:
        return P.array(s)[None],0
    edits,raw=P.construction(s)
    count=len(edits)
    # For each of 8x5x4 directed pairs and every legal second edit, verify
    # disjoint changed addresses, local swap and exact operation multiplicity.
    n=2 if s[0]==2 else 5
    assert count==8*5*4*n and len({tuple(t) for t in edits})==count
    a,b,c=np.split(raw[1:],3)
    assert np.all(np.count_nonzero(a!=raw[0],axis=1)==2)
    assert np.all(np.count_nonzero(b!=raw[0],axis=1)==1)
    assert np.array_equal(c,a+b-raw[:1])
    return raw,count


def audit(t,basis,grade,record,n,truth):
    s=basis['s']
    x,y=t['x'][:n],t['y'][:n]
    require(basis['prefix']==sha([x,y]) and basis['raw']==lower(s))
    require(record['anchor']==basis['sha']==sha(basis['raw'].encode())==grade['artifact'])
    W.eligible(record['cost'])
    raw,count=bank(s)
    # Roll out unique programs once and invert the deduplication for all ties.
    models,idx=np.unique(raw,axis=0,return_inverse=True)
    idx=idx.ravel()
    assert (len(raw),len(models))==(record['count'],record['distinct'])
    if s[0]>=2:
        assert len(models)==(481 if s[0]==2 else 976)
    z=many(models,x)
    yy=np.ravel(y)
    d=z-z.mean(1)[:,None]
    g=(d*(yy-yy.mean())).sum(1)/np.maximum(1e-30,(d*d).sum(1))
    b=yy.mean()-g*z.mean(1)
    loss=((z*g[:,None]+b[:,None]-yy)**2).sum(1)
    q=np.zeros(len(models))
    hits=np.zeros(len(models),int)
    for w,ref,value in truth:
        u=many(models,w)
        hits+=(u==ref).sum(1)
        q+=np.maximum(8.-np.abs(u*g[:,None]+b[:,None]-value),0.).sum(1)/8
    q=q[idx]/1792
    hits=hits[idx]
    loss=loss[idx]
    stored=bytes.fromhex(record['values'])
    assert sha(stored)==record['scores']
    stored=np.frombuffer(stored,dtype='<f8')
    assert stored.shape==q.shape and abs(grade['q']-q[0])<1.e-11
    err=np.max(abs(stored-q))
    require(err<1.e-12,'envelope values')
    for j,k in enumerate(('anchor','wire','temporal','coupled')):
        sub=np.r_[0,np.arange(1+(j-1)*count,1+j*count)] if j else np.array([0])
        a=record['blocks'][k]
        best=int(sub[q[sub].argmax()])
        require(a['index']==best and abs(a['q']-q[best])<1.e-12)
        require(a['hits']==hits[best] and a['exact']==max(hits[sub]))
        require(a['better']==sum(q[sub]>q[0]+1.e-12))
        require(abs(a['loss']-loss[best])<1.e-7)
    return dict(syntax=len(raw),distinct=len(models),altered=int(s[0]>=2),
                all_bytes=int(sha(q.tobytes())==record['scores'])),float(err)


def main():
    tic=time.process_time()
    out=defaultdict(list)
    stats=Counter()
    checked=[]
    peak=0.
    for buyer in BUYERS:
        stage=[W.archive(W.HERE,key+'-'+buyer) for key in ('buy','base','grade-base','reach')]
        for t,a,r,e in zip(*stage,strict=True):
            assert t['sha']==a['sha']==r['sha']==e['sha']
            s,g,c=T.verify(t,buyer)
            truth=[]
            for x in W.goals(t['g']):
                h=W.signal(s,x)[0].ravel()
                truth.append((x,h,g*h+c))
            for n in (16,32):
                name='reheat-minimum'+('-cold' if n==32 else '')
                record=e['trials'][str(n)]
                work,err=audit(t,a['arms'][name],r['arms'][name][str(n)],record,n,truth)
                stats.update(work)
                stats['caps']+=1
                peak=max(peak,err)
                checked.append(record['scores'])
                if t['k'] in ('Fade','Trail'):
                    out[f"{buyer}/{t['k']}/{n}"].append([record['blocks'][j]['q'] for j in
                        ('anchor','wire','temporal','coupled')])
    assert all(len(rows)==8 for rows in out.values())
    means={k:[fsum(values)/8 for values in zip(*v)] for k,v in out.items()}
    print(json.dumps(dict(stats=stats,max_error=peak,commit=sha(checked),q=means,
            cpu_seconds=time.process_time()-tic),sort_keys=True,indent=2))


if __name__=='__main__':
    main()
