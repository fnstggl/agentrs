"""Check all frozen decisions at the history level, using both refits."""
from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parent

def read(tag,start):
    rows=[json.loads(line) for k in range(8) for line in (root/f'lag_{tag}_{k}.jsonl').read_text().splitlines()]
    assert [r['i'] for r in rows]==list(range(start,start+64))
    return rows

def check_fit():
    # Recover the live ranker from 3840 candidate pairs with NumPy.
    rows=read("practice",99100)
    pairs=[]
    for r in rows:
        assert len(r['rows'])==4
        for block in r['rows']:
            assert len(block)==len(set(c[2] for c in block))==6
            for i,(x,v,k) in enumerate(block):
                for y,w,j in block[:i]:
                    pairs.append([*(np.array(x)-y),np.tanh(np.log((w+.001)/(v+.001)))])
    Z=np.array(pairs)
    X=Z[:,:7]
    expected=np.linalg.solve(X.T@X+np.eye(7),X.T@Z[:,7])
    weights=json.loads((root/'lag_weights.json').read_text())
    np.testing.assert_allclose(expected,weights['live'],rtol=0,atol=1e-10)

def lags(tree):
    def leaves(t):
        if isinstance(t,int):
            assert 0<=t<12
            return [t]
        assert len(t)==3 and t[0] in (0,1)
        return leaves(t[1])+leaves(t[2])
    ids=sorted(leaves(tree),key=lambda v:v%4)
    assert [v%4 for v in ids]==list(range(4))
    return [v//4 for v in ids]

def audit(H):
    brain=['variance','info','similar','random','batch','blind','crossBuyer']
    edit=['fixed','wrong','swap','noDelay','memoryless']
    data={k:[] for k in ['live',*brain,*edit,'committee']}
    exact={k:[] for k in ['live',*brain,'restart','fixed','wrong'] if k!='restart'}
    for h in H:
        assert len(h['tests'])==2
        a,b=h['tests']
        assert a['locked']==b['locked'] and a['otherLag']!=None
        assert all(i!=j for i,j in zip(a['trueLag'],b['trueLag']))
        for w,u in ((a,b),(b,a)):
            ids=lambda z,k:[v[0] for v in z['result'][k]['trace']]
            for k in ['live',*brain,'memoryless']:
                trace=w['result'][k]['trace']
                assert len(set(ids(w,k)))==len(trace)==4
                assert all(0<=v[0]<24 and len(v)==4 and np.isfinite(v).all() for v in trace)
                assert trace[0][:3]==u['result'][k]['trace'][0][:3]
                data[k].append(w['result'][k]['loss'])
                if k!='memoryless':
                    exact[k].append(lags(w['result'][k]['tree'])==w['trueLag'])
            assert ids(w,'live')==ids(w,'memoryless')==ids(u,'crossBuyer')
            for k in ('random','batch','blind'):
                assert ids(w,k)==ids(u,k)
            assert lags(w['result']['live']['tree'])==w['ownLag']
            assert lags(w['foreign'])==w['otherLag']
            for k,t in [('fixed','locked'),('wrong','foreign')]:
                exact[k].append(lags(w[t])==w['trueLag'])
            for k in ['fixed','wrong','swap','noDelay','committee']:
                data[k].append(w['alternatives'][k])
    raw={k:np.array(v) for k,v in data.items()}
    assert all(v.shape==(128,2) and np.isfinite(v).all() and (v>=0).all() for v in raw.values())
    ix=np.random.default_rng(63172).integers(64,size=(10000,64))
    def test(d):
        lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5])
        omit=np.sort(d)[:-1].mean()
        return dict(gap=d.mean(),lo=lo,hi=hi,wins=int(sum(d>0)),omit=omit,
                    passed=bool(lo>0 and omit>0))
    tests={k:[test(d) for d in (x-raw['live']).reshape(64,2,2).mean(1).T] for k,x in raw.items() if k!='live'}
    ok=lambda names:all(t['passed'] for k in names for t in tests[k])
    return dict(loss={k:v.mean(0).tolist() for k,v in raw.items()},tests=tests,
                exact={k:int(sum(v)) for k,v in exact.items()},structure=ok(edit),investigation=ok(brain),
                eight=np.mean([w['eight'] for h in H for w in h['tests']]),
                restart=np.mean([w['restart'] for h in H for w in h['tests']]),
                components=sum(h['componentFits'] for h in H),ms=sum(h['ms'] for h in H))
if __name__=='__main__':
    check_fit()
    print(json.dumps(audit(read('trial',100200)),indent=2))
