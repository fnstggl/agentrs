"""Synthetic development fixtures. The public panel is outside this script."""
from itertools import permutations
import json
import random
import resource
import time
from precedence.review import rival

PAIR=list(permutations(range(6),2))
REVERSE=[PAIR.index((b,a)) for a,b in PAIR]


def read(mode,p,word):
    relation=set()
    out=[]
    for i,q in enumerate(word):
        if mode<2:
            out.append(int(i>mode and word[i-1-mode]==q))
            continue
        a,b=PAIR[p[q]]
        conflict=(b,a) in relation
        out.append(int(conflict))
        if conflict and mode==2:
            continue
        if conflict:
            relation={(u,v) for u,v in relation if v!=a}
        pred={u for u,v in relation if v==a}|{a}
        succ={v for u,v in relation if u==b}|{b}
        assert not pred&succ
        relation.update((u,v) for u in pred for v in succ)
    return out


def wrong(m,p,x,y):
    return sum(sum(a!=b for a,b in zip(read(m,p,w),v,strict=True))
               for w,v in zip(x,y,strict=True))


def exercise(mode,seed):
    rng=random.Random(seed)
    p=rng.sample(range(30),30)
    def ask(word):
        return [r^int(rng.random()<.1) for r in read(mode,p,word)]
    start=time.process_time()
    rec=rival.active(ask)
    cpu=time.process_time()-start
    x,y=rec['x'],rec['y']
    assert len(x)==len(y)==len(rec['events'])==32 and x[:2]==rival.OPEN
    for i,z in enumerate(rec['events']):
        assert z['before']==rival.digest([x[:i],y[:i],x[i]])
    assert set(sum(x[:16],[]))==set(range(30))
    result=dict(seed=seed,mode=mode,receipt=rival.digest(rec),cpu=cpu,work=rec['work'],caps={})
    # A distinct engineering distribution with no repeated-command override.
    g=random.Random(seed+2000000)
    test=[g.choices(range(30),k=36) for _ in range(128)]
    target=[read(mode,p,w) for w in test]
    for n in (16,32):
        x0,y0=x[:n],y[:n]
        start=time.process_time()
        (m,q),bill=rival.solve(x0,y0)
        elapsed=time.process_time()-start
        assert m>=2 and sorted(q)==list(range(30))
        raw=wrong(m,q,x0,y0)
        assert min(raw,n*24-raw)==bill['best']
        for v in bill['survivors']:
            a=wrong(v[0],v[1:31],x0,y0)
            assert v[-1]==(n*24-a if bill['sign'] else a)
        result['caps'][n]=dict(cpu=elapsed,lock=rival.digest([m,q,bill]),mode=m,
            measured=raw,true_errors=wrong(mode,p,x0,y0),counters=bill['counters'],
            fresh=4608-wrong(m,q,test,target))
    return result


def main():
    data=[exercise(m,g) for g in (249,250,251) for m in (2,3)]
    print(json.dumps(dict(data=data,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     sort_keys=True,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    main()
