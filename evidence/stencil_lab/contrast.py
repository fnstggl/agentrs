"""Descriptive paired intervals. A single prior, not independent histories."""
import numpy as np
import json,sys
from .audit import require

def compare(rows):
    out={}
    sample=np.random.default_rng(902).integers(16,size=(20000,16))
    for kind in ('two','three','keep','relabel'):
        g=[r for r in rows if r['kind']==kind]
        require([r['seed'] for r in g]==list(range(2000,2016)))
        def values(n,k):
            return np.array([sum(r['scores'][str(n)]['correct'][k]) for r in g])/256.
        def interval(x):
            q=x[sample].mean(1)
            return [float(x.mean()),*np.quantile(q,[.025,.975]).tolist()]
        d={}
        for n in [16,32]:
            for k in ('fixed','learn','plain','random','shuffled','prefix','repeat','cut','sham','restore'):
                d[f'lock - {k} at {n}']=interval(values(n,'lock')-values(n,k))
            d[f'cut - fixed at {n}']=interval(values(n,'cut')-values(n,'fixed'))
            d[f'learn - plain at {n}']=interval(values(n,'learn')-values(n,'plain'))
        for k in ('lock','learn','plain'):
            d[k+' 32 - 16']=interval(values(32,k)-values(16,k))
        for k in ('lock','learn','plain'):
            d['updated - '+k+' at 32']=interval(values(32,'updated')-values(32,k))
        out[kind]=d
    return out

if __name__=='__main__':
    with open(sys.argv[1]) as f:
        next(f)
        print(json.dumps(compare(list(map(json.loads,f))),indent=1))
