"""One disjoint engineering fixture for both arrival orders."""
import json
import math
import random
import resource
import time
from residency.review import rival


def read(mode,sizes,word,cap,h=0):
    q=[]
    out=[]
    for i,k in enumerate(word):
        if mode<=1:
            out.append(h^int(i>mode and word[i-mode-1]==k))
            continue
        hit=k in q
        out.append(h^int(hit))
        if not hit:
            while sum(sizes[j] for j in q)+sizes[k]>cap:
                q.pop(0)
            q.append(k)
        elif mode==3:
            q.remove(k)
            q.append(k)
    return out


def likelihood(spec,x,y):
    m,v=spec
    return math.prod(sum(read(m,v,a,c,y[0][0])==r for c in (16,17,18))
                     for a,r in zip(x,y,strict=True))


def trial(mode):
    rng=random.Random(37833)
    sizes=[rng.randint(4,8) for _ in range(20)]
    h=rng.randrange(2)
    def call(w):
        return read(mode,sizes,w,rng.randint(16,18),h)
    start=time.process_time()
    a=rival.active(call)
    elapsed=time.process_time()-start
    x,y=a['x'],a['y']
    assert x[:2]==rival.OPEN and len(x)==len(y)==32 and len(a['events'])==32
    assert a['work']['moves']==576 and a['work']['replies']==512
    for i,q in enumerate(a['events']):
        assert q['before']==rival.stamp([x[:i],y[:i],x[i]])
    result=dict(buyer_cpu=elapsed,lock=rival.stamp(a),work=a['work'],fits={})
    for n in (16,32):
        t=time.process_time()
        p,r=rival.solve(x[:n],y[:n])
        duration=time.process_time()-t
        for spec,label in ((p,'issued_multiplicity'),(r['peak'],'peak_multiplicity')):
            assert likelihood(spec,x[:n],y[:n])==r[label]
        assert p[0]==mode
        if n==32:
            assert r['complete'] and r['collected']==1 and p[1]==sizes
        result['fits'][n]=dict(work=r,spec=p,cpu=duration,
                              errors=sum(u!=v for u,v in zip(p[1],sizes,strict=True)))
    return result


if __name__=='__main__':
    records={k:trial(k) for k in (2,3)}
    print(json.dumps(dict(peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                         records=records),sort_keys=True,separators=(',',':'),allow_nan=False))
