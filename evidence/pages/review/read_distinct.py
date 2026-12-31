"""Distinct on regenerated Rival support. Use equivalence matrices as keys."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from pages.review import rival as engine, rival_buyer as design
if __package__:
    from .read_world import HERE,OPEN,archive,sha,require
    from .read_tape import verify
    from .read_pool import outputs
    from .read_rival import refit,evidence
    from .read_twin import initial
else:
    from read_world import HERE,OPEN,archive,sha,require
    from read_tape import verify
    from read_pool import outputs
    from read_rival import refit,evidence
    from read_twin import initial


def first_indices(m):
    code=m[:,2:]
    equal=code[:,None,:]==code[:,:,None]
    packed=np.packbits(equal.reshape(len(m),-1),axis=1)
    key=np.column_stack((m[:,:2].astype('u1'),packed))
    first={}
    for i,row in enumerate(key):
        first.setdefault(row.tobytes(),i)
    return np.array(list(first.values()))


def verify_distinct(t,totals):
    verify(t,'distinct')
    rng=np.random.default_rng(424701)
    direct,markers=design.broad(rng)
    initial_bank=design.prior(rng)
    bill=Counter()
    require(len(first_indices(initial_bank))==len(initial_bank))
    checked=[]
    for n,r in enumerate(t['events']):
        x,y=t['x'][:n],t['y'][:n]
        if n<8:
            m,p=design.seedbank(initial_bank,x,y,bill)
            d=evidence(m,x,y)if x else np.zeros((len(m),2))
        else:
            m,d=refit(x,y,bill)
            keep=first_indices(m)
            removed=len(m)-len(keep)
            if len(m)>28:
                bill['replicas']+=removed
                bill['forecast_history']-=removed*6*n
                totals['augmented']+=1
                totals['affected']+=int(removed>0)
            m,d=m[keep],d[keep]
            p=engine.weights(m,d)
        prior=np.choose(m[:,0],[.2,.1/27,.1/(384 if n<8 else engine.COUNT),.1/(384 if n<8 else engine.COUNT)])
        w=prior[:,None]*np.power(1./19,d-d.min())
        w/=w.sum()
        require(np.max(np.abs(w-p))<1.e-12)
        gain=None
        support=len(m)
        if n<2:
            tag,word='opening',OPEN[n]
        elif 4<=n<11 and float(p[:28].sum())>.65:
            tag,word='marker',markers[n-4]
        elif n<8:
            tag,word='direct',direct[n-2]
        else:
            tag='adaptive'
            word,gain,support=design.choose(m,p,rng,bill)
        require(word==t['x'][n]and tag==r['policy'])
        z=outputs(m,[word])[:,0]
        bill['forecast_ticks']+=z.size
        predictions=.05+.9*(p[:,0]@z+p[:,1]@(1-z))
        require(r['forecast']==predictions.tolist()and r['information']==gain)
        require(r['simple']==float(p[:28].sum()) and r['trials']==bill['questions'])
        require(r['members']==len(m)and r['support']==support)
        checked.append([sha(m.tobytes()),sha(r)])
    require(dict(bill)==t['work'])
    totals['orders']+=len(checked)
    totals['removed']+=bill['replicas']
    totals['questions']+=bill['questions']
    return sha(checked)


def audit(root):
    past=json.loads(Path(__file__).with_name('read_rival.json').read_bytes())
    expected={(g,k):[n,a,b]for g,k,n,_,_,a,b in past['removal_first']}
    totals=Counter()
    entries=[]
    changed=[]
    for before,t in zip(archive(root,'buy-rival'),archive(root,'buy-distinct'),strict=True):
        g,k=t['g'],t['k']
        h=verify_distinct(t,totals)
        j=initial(t['x'],before['x'])
        if j is None:
            require((g,k)not in expected and t['y']==before['y'])
        else:
            require([j,t['x'][j-1],before['x'][j-1]]==expected[g,k])
            require(t['y'][:j-1]==before['y'][:j-1])
            changed.append([g,k,j])
        entries.append([g,k,t['sha'],h])
    return dict(first=changed,stats=totals,digest=sha(entries))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,separators=(',',':')))
