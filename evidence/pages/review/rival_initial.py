"""Narrower single-law, no-choice engineering check."""
import time
import numpy as np
import resource
if __package__:
    from . import rival as r
else:
    import rival as r


def response(x,buckets,law):
    state=np.zeros(len(x),int)
    ans=[]
    for row in x.T:
        t=buckets[row//8]
        h=row%8+1
        next=state+h+4*((state>0)&(t!=(head if law==3 else last))) if ans else h
        over=next>12
        head=np.where(over,t,head) if ans else t
        last=t
        state=np.where(over,h,next)
        ans.append(over.astype(int))
    return np.array(ans).T

def fixture(seed,mode,pattern):
    rnd=np.random.default_rng(seed)
    membership=rnd.permutation(28)//7
    x=rnd.integers(224,size=(32,6))
    if pattern!='rand':
        x=x//8*8+np.array([0,7,0,7,0,7])
        if pattern=='mixed':
            x[4::3]=rnd.integers(224,size=(10,6))
    x[0]=0
    x[1]=7
    clean=response(x,membership,mode)
    truth=np.array(sorted(np.where(membership==i)[0].tolist()for i in range(4))).ravel()
    return x,clean^(rnd.random((32,6))<.05),clean,truth
def run(seed,g,p,n,w):
    x,y,z,v=fixture(seed,g,p)
    t=time.process_time()
    raw,bill=r.beam(x[:n].astype('i4'),y[:n].astype('i4'),0,g,3,w,128)
    dur=time.process_time()-t
    stats=[bill[field]for field in r.FIELDS]
    rows=np.asarray([[int(np.count_nonzero(y[:n]!=response(x[:n],p[2:],g)))]+sum(r.spec(p)[2],[])for p in raw])
    hits=np.flatnonzero(np.all(rows[:,1:]==v,axis=1))
    for q in rows[:2]:
        buckets=np.argsort(q[1:])//7
        assert q[0]==np.count_nonzero(y[:n]!=response(x[:n],buckets,g)),(q[0],np.count_nonzero(y[:n]!=response(x[:n],buckets,g)),g)
    print(seed,p,n,g,np.count_nonzero(y[:n]!=z[:n]),rows[:,0].min(),np.sum(rows[:,0]==rows[:,0].min()),len(hits),stats[7],round(dur,3),resource.getrusage(0).ru_maxrss,flush=True)
if __name__=='__main__':
 for g in (2,3):
  for p in ['direct','mixed','rand']:
   for n in (16,32):run(670129,g,p,n,16384)
