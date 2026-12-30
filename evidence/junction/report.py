from collections import Counter
import json
import numpy as np
from lab.decide import structural

def rows():
    for h in range(6210,6218):
        with open(f'junction/{h}.jsonl') as f:
            yield from map(json.loads,f)

def main():
    data=list(rows())
    assert len(data)==64 and len({(r['h'],r['kind']) for r in data})==64
    kinds=list(dict.fromkeys(r['kind'] for r in data))
    print('failure counts',Counter(r.get('failure','ok') for r in data))
    print('selection',Counter(r.get('plan',['none'])[0] for r in data))
    print('live work',sum((Counter(r['work']) for r in data),Counter()))
    print('cpu per case live',sum(r.get('cpu',0.) for r in data)/64)
    boots=np.random.default_rng(930413).integers(0,8,(20000,8))
    def interval(delta):return np.percentile(delta[boots].mean(1),[2.5,97.5])
    lower,lib,harm=[],[],[]
    passed=True
    for n in ('16','32'):
        def score(name):
            return np.array([r.get(n,{}).get(name,{}).get('within',0.) for r in data]).reshape(8,8)
        names=['live','cut','restored','factor','inverse','raw']
        if n=='32':names+=['factor_locked','inverse_locked','raw_locked']
        print(n,'by layout',*names)
        L=score('live')
        for j,k in enumerate(kinds):
            print(k,*['%.5f'%score(a)[:,j].mean() for a in names])
        print(n,'pooled edits','mean','delta','95% interval','same VM /48','same prediction /48')
        for a in names:
            s=score(a)
            diff=(L-s)[:,:6].mean(1)
            lo,hi=interval(diff)
            same=[sum(r[n][a][key]==r[n]['live'][key] for r in data if r['kind'] in kinds[:6]) for key in ('vm','hash')]
            print(a,'%.7f %.7f [%.7f,%.7f]'%(s[:,:6].mean(),diff.mean(),lo,hi),*same)
            if a in ('live','cut','restored'):continue
            (lib if a.startswith(('raw','inverse')) else lower).append((n,lo))
            harm.extend(interval((s-L)[:,j])[1] for j in (6,7))
            passed &= interval((score('cut')-s)[:,:6].mean(1))[0]<=0
        for a in ('factor','inverse','raw'):
            print(n,a,'cpu per case',sum(r[n][a]['cpu'] for r in data)/64,
                  sum((Counter(r[n][a]['work']) for r in data),Counter()))
    edges=[r for r in data if r.get('changed')]
    print('verified edits with clamp',len(edges),'of 48')
    def worst(d):return [min(v for k,v in d if k==n) for n in ('16','32')]
    print('restart lower',worst(lower),'library lower',worst(lib),'harm upper',max(harm))
    print('screen',structural(worst(lower),worst(lib),harm,len(edges)==48 and passed))
    print('cases below 1',[(r['h'],r['kind'],r['16']['live']['within'],r['32']['live']['within']) for r in data if min(r[n]['live']['within'] for n in ('16','32'))<1])
if __name__=='__main__':main()
