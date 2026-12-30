"""Independent check of each proposed pair, payoff mask and conditional stop.
Check feasibility by an LP solver without reading the ray construction.
"""
import json,sys
from itertools import product
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from .optics_read import truth

def audit(h):
    cases=truth(h['perm'])
    perm=h['perm'].copy()
    perm[0],perm[4]=perm[4],perm[0]
    cases['rewired']=truth(perm)['stress']
    for name,d in h['jobs'].items():
        y=np.array(cases[name])
        g=d['groups']
        assert g==sorted(a&b for a in h['memory'][0] for b in h['memory'][1] if a&b)
        c=np.array([[int(j&m).bit_count() for m in g] for j in range(512)])
        z=np.column_stack((c,-np.ones(512,dtype=int)))
        dense=np.array(list(product(range(1,6),repeat=len(g))))
        votes=(dense@(2*c-c[-1]).T>=0)
        unique=np.unique(votes,axis=0)
        unobserved=set(range(512))
        rows=d['data']['live']
        for k,v in d['data'].items():
            assert len(v)==len(dict(v))<=32 and v[:8]==rows[:8]
            assert all(y[j]==t for j,t in v)
            unobserved.difference_update(dict(v))
        assert len(unobserved)==d['denominator']
        assert d['data']['passive'][:d['at']]==rows[:d['at']]
        assert d['data']['prior'][:d['at']]==rows[:d['at']]
        assert len(rows)==len(d['trace'])+8
        d['exposure']=[]
        for n,(j,mode,m,v,zero,one,amb) in enumerate(d['trace'],8):
            ix,b=zip(*rows[:n])
            a=np.array(b)^y[0]
            support=unique[(unique[:,ix]==a).all(1)]
            assert j==rows[n][0] and m==len(support) and v==support[:,j].sum()
            assert (m>1)==(mode=='compact')
            for answer,w in enumerate([zero,one]):
                assert min(w)>0 and np.all((z[list(ix)]@w)*(2*a-1)>0)
                assert (z[j]@w)*(2*answer-1)>0
            if m and ((v==0 and y[j]!=y[0]) or (v==m and y[j]==y[0])):
                d['exposure'].append(n+1)
        assert d['scores']['live16']==d['scores']['replay32']
        for n in [16,32]:
            assert d['scores'][f'live{n}']==d['scores'][f'restored{n}']==d['scores'][f'restart{n}']
            for k in ['live','prior','passive','blind']:
                v=d['data'][k][:n]
                xx,b=zip(*v)
                err=(votes[:,xx]!=(np.array(b)^y[0])).sum(1)
                ii=min(range(len(dense)),key=lambda j:(err[j],sum(dense[j]),max(dense[j]),j))
                ans=votes[ii]^y[0]
                miss=np.flatnonzero(ans!=y)
                score=[len(unobserved.intersection(miss)),len(miss)]
                if k=='live':assert score==d['scores'][f'compact{n}']
                if d['modes'][k+str(n)]!='affine':
                    assert score==d['scores'][k+str(n)]
        # For a declared stop test every distinct feature point. A strict
        # feasible solution can be scaled so every margin is at least one.
        if d['status']=='determined':
            ix,b=zip(*rows)
            A=z[list(ix)]*(1-2*(np.array(b)^y[0]))[:,None]
            def possible(B):
                sol=linprog(np.zeros(z.shape[1]),A_ub=B,b_ub=-np.ones(len(B)),
                            bounds=(1,None),method='highs')
                assert sol.status in [0,2]
                return sol.x
            q=possible(A)
            assert q is not None
            for v in np.unique(z,axis=0):
                assert abs(v@q)>1e-7
                assert possible(np.vstack((A,v if v@q>0 else -v))) is None
            ans=(z@q>0)^y[0]
            for key,result in [('live32',ans),('cut32',ans[np.arange(512)&~1])]:
                miss=np.flatnonzero(result!=y)
                assert [len(unobserved.intersection(miss)),len(miss)]==d['scores'][key]
        # Any classifier on the same sensor counts must make at least
        # this many errors, even given every label.
        codes=np.unique(c,axis=0,return_inverse=True)[1].ravel()
        ones=np.bincount(codes,weights=y)
        d['minimum']=int(np.minimum(ones,np.bincount(codes)-ones).sum())

def estimate(hist):
    sample=np.random.default_rng(7091).integers(len(hist),size=(20000,len(hist)))
    def ci(a):
        return [round(float(x)*100,4) for x in [a.mean(),*np.quantile(a[sample].mean(1),[.025,.975])]]
    result={}
    for name in hist[0]['jobs']:
        rows=[h['jobs'][name] for h in hist]
        score={k:np.array([1-d['scores'][k][0]/d['denominator'] for d in rows]) for k in rows[0]['scores']}
        cert=[d for d in rows if d['status']=='determined']
        result[name]=dict(quality={k:ci(v)[0] for k,v in score.items()},
           effects={k:ci(score['live'+k[-2:]]-v) for k,v in score.items() if not k.startswith('live')},
           exact={k:sum(d['scores'][k][1]==0 for d in rows) for k in score},
           conditionally_certain=len(cert),wrong_cert=sum(d['scores']['live32'][1]>0 for d in cert),
           status=Counter(d['status'] for d in rows),modes=Counter(d['modes']['live32'] for d in rows),
           minimum=[d['minimum'] for d in rows],purchases=[len(d['data']['live']) for d in rows],
           exposed=[d['exposure'] for d in rows],tested=sum(d['denominator'] for d in rows))
    result['total']=dict(vm=sum(d['vm'] for h in hist for d in h['jobs'].values()),
        live_calls=sum(len(d['data']['live']) for h in hist for d in h['jobs'].values()))
    return result

if __name__=='__main__':
    hist=[]
    for k in range(70810,70826):
        h=json.loads((Path(sys.argv[1])/f'{k}.json').read_text())
        assert h['seed']==k
        audit(h)
        hist.append(h)
    print(json.dumps(estimate(hist),indent=2,sort_keys=True))
