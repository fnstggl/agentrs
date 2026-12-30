"""Post hoc cost sensitivity. No change to the registered gate."""
import json,sys
from collections import Counter
import numpy as np
from .reg_report import transitions,refitted,walk,check
from .role_report import environment
from .roles import evolve,BASE
from random import Random


def replay(r):
    k=r['k']
    a=r['bill']['acquire']
    mem=tuple(tuple(tuple(col) for col in t) for t in r['bank'])
    data=r['data']
    groups=[data[:8],data[8:16],data[16:24],data[24:]]
    u,v=environment(k,r['kind'])
    rng=Random(f'{k}/heldout')
    Q=[[rng.randrange(16) for _ in range(15)] for _ in range(256)]
    def accuracy(g,n):
        t=transitions(g)
        l=refitted(t,data[:n])[0]
        return sum(l[list(walk(t,w))[-1]]==v[list(walk(u,w))[-1]] for w in Q)/len(Q)
    out={}
    for n in (16,32):
        work=a['transitions']+a.get('forecast_steps',0)
        if n==16:
            work+=9*396*144*4
        else:
            work+=r['bill']['updated']['transitions']+r['bill']['rank_updated']['transitions']
        live=accuracy(r['graphs']['live' if n==16 else 'updated'],n)
        for direction,rounds in [('below',work//(396*4*(144 if n==16 else 336))),
                                 ('above',work//(396*4*(144 if n==16 else 336))+1)]:
            meter=Counter()
            p=evolve((BASE,()),groups[:n//8],mem,f'{k}/cold',rounds,meter)[0][0]
            check((meter['transitions']<=work)==(direction=='below'))
            out[str(n)+direction]=dict(rounds=rounds,work=work,cold_work=meter['transitions'],
                              graph=p,cold=accuracy(p,n),live=live,refit32=accuracy(p,32))
    return dict(k=k,kind=r['kind'],points=out)


def report(rows):
    ix=np.random.default_rng(9502).integers(8,size=(20000,8))
    for c in ('counter','compound'):
        rec=sorted([r for r in rows if r['kind']==c],key=lambda r:r['k'])
        check([r['k'] for r in rec]==list(range(13000,13032)))
        for name in rec[0]['points']:
            z=[r['points'][name] for r in rec]
            d=np.array([v['live']-v['cold'] for v in z]).reshape(8,4).mean(1)
            print(c,name,z[0]['rounds'],z[0]['work'],z[0]['cold_work'],
                  *[round(float(x),6) for x in [np.mean([v['cold'] for v in z]),d.mean(),
                                    *np.quantile(d[ix].mean(1),[.025,.975])]])


if __name__=='__main__':
    if len(sys.argv)>1:
        report(list(map(json.loads,sys.stdin)))
    else:
        for r in map(json.loads,sys.stdin):
            if r['kind'] in ('counter','compound'):
                print(json.dumps(replay(r)),flush=True)
