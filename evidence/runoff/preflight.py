"""Count identifiability and attainable quality on paid openings and solo lines."""
from itertools import permutations,product
from math import erfc,sqrt
from pathlib import Path
from collections import Counter
import time,sys
import numpy as np
from lab.runoff import build,feature,fit,quality,check
from work.route import canonical,digest,commit_once
from .host import SIGMA,source,detail,port,goals,charges,KINDS


def error(d):
    return .5*erfc(d/(2*sqrt(2)*SIGMA))


def signature(row):
    return tuple(int(v) for v in row//np.gcd.reduce(row))


def reduced():
    solo = [[18*i+17]*6 for i in range(4)]
    duo = [[18*i+17,18*j+17]*3 for i,j in permutations(range(4),2)]
    def rollout(k,c,p):
        spec = k,list(c)+[4]*4,[list(p[:2]),list(p[2:]),[4,5],[6,7]],1
        return [detail(spec,w)[1] for w in solo+duo]
    choices = [p for p in permutations(range(4)) if p[0]<p[2]]
    keys = list(product(KINDS[-2:],product(range(2,5),repeat=4),choices))
    table = np.array([rollout(*key) for key in keys])
    h = [Counter(signature(row[:b]) for row in table) for b in (4,16)]
    # These two differ in assignment only.
    p = rollout('Direct',[4]*4,(0,2,1,3))
    q = rollout('Direct',[4]*4,(0,3,1,2))
    check(p[:4]==q[:4] and p!=q)
    return dict(models=len(table),classes=[len(t) for t in h],largest=[max(t.values()) for t in h],
                sha=digest(canonical(table.tolist())),joint=[p,q])


def screen(g):
    x = [[4],[22]]+[[18*i+17]*6 for i in range(8)]
    q = goals(g)
    check(len(set(map(tuple,q)))==len(q))
    records,signals = {},{}
    for k in KINDS:
        spec = source(g,k)
        ask = port(spec,g)
        y = [ask(w) for w in x]
        raw = build(*(spec[:3] if k in KINDS[-2:] else (k,))).dump()
        z = feature(raw,x+q)
        actual = []
        for i,w in enumerate(x+q):
            t,m = detail(spec,w)
            check(z[i]==t[-1] and abs(m-spec[-1]*z[i])<=1e-12)
            actual.append(m)
        signals[k] = np.array(actual[:10])
        fitted = fit(z[:10],y)
        gap = float(np.ptp(signals[k][2:]))
        if k in KINDS[-2:]:
            check(gap>4)
        records[k] = dict(sha=digest(raw.encode()),bytes=len(raw),y=y,signal=actual[:10],gap=gap,
                          gain=fitted,hits=quality(z[10:]*fitted,actual[10:]),
                          goals=digest(canonical(actual[10:])),exact=len(q))
    check(records['Direct']['y'][:2]==records['Transit']['y'][:2])
    d = signals['Direct']-signals['Transit']
    check(np.count_nonzero(np.abs(d)>1.e-8)==4)
    check(np.allclose(np.subtract(records['Direct']['y'],records['Transit']['y']),d))
    norm = float(np.linalg.norm(d))
    m = feature(build('Keep').dump(),q)
    check(quality(m*fit(np.array([]),[]),[detail(('Keep',[],[],1),w)[1] for w in q])[0]==128)
    return dict(key=g,x=x,bill=charges(x),rows=records,norm=norm,pair_error=error(norm),
                best_solo_error=error(float(max(abs(d)))),stop=len(q))


if __name__=='__main__':
    start = time.process_time()
    output = dict(small=reduced(),panel=[screen(g) for g in range(82100,82108)])
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical(output)+b'\n')
    print(digest(canonical(output)),time.process_time()-start,output['small'])
