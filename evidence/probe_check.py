"""Judge-only diagnostics from the recorded indices. Never used to select a row."""
import json
import sys
import numpy as np


def describe(stream):
    def environment(seed,i):
        r=np.random.default_rng(seed+400)
        # Reconstruct the independent generator, skipping smooth-law parameters.
        r.uniform(.85,1.15,3)
        r.uniform(.82,1.18,3)
        return r.uniform(.3,.65),r.uniform(-.15,.15)

    results=[]
    for d in stream:
        seed,i=d['seed'],d['idx']
        slope,shift=environment(seed,i)
        methods={}
        for name,entry in d['logs'].items():
            near,wired,ess,events=[],[],[],[]
            for j,p in enumerate(entry['tasks']):
                replay=name=='replay'
                rng=np.random.default_rng(seed+100+2*j if replay else seed+400+j)
                pair=rng.choice(4,2,replace=False)
                X=rng.uniform(-1,1,(32 if replay else 1040,4))
                ids=np.array(p['ids'])
                assert len(set(ids))==8 and min(ids)>=0 and max(ids)<(8 if replay else 1024)
                u,v=X[16+ids][:,pair].T
                near.extend(abs(u+slope*v-shift)<.05)
                wired.append(np.array_equal(p['cols'],pair))
                ess.append(p['ess'])
                events.append(np.mean(u+slope*v>shift))
                if name in ('restore','cross'):
                    assert p['ids']==d['logs']['adaptive']['tasks'][j]['ids']
                    if name=='restore':
                        assert p==d['logs']['adaptive']['tasks'][j]
            methods[name]=dict(near=int(sum(near)),exact_role=int(sum(wired)),
                               ess=ess,above=np.mean(events))
        results.append(methods)
    scores={}
    for name in results[0]:
        m=[a[name] for a in results]
        scores[name]=dict(near=sum(t['near'] for t in m),ordered=sum(t['exact_role'] for t in m),
                          effective=np.median([t['ess'] for t in m],axis=0).round(2).tolist(),
                          one_left=sum(t['ess'][-1]<1.1 for t in m))
    return scores


def check(blocks):
    assert [u['idx'] for u in blocks]==list(range(12))
    keys=[]
    for b in blocks:
        assert b['seed']==1376000+2000*b['idx']
        assert [r['case'] for r in b['rows']]==3*['compose']+3*['switch']+['old']
        keys.extend([r['seed'] for r in b['rows']])
    assert len(set(keys))==84
    out=dict(acquisition=describe(blocks))
    for c in ('compose','switch','old'):
        hist=[[r for r in b['rows'] if r['case']==c] for b in blocks]
        means={k:np.array([np.mean([r['mse'][k] for r in group],axis=0)
                           for group in hist]) for k in hist[0][0]['mse']}
        gain=means['cal_random'][:,-1]-means['cal_adaptive'][:,-1]
        out[c]=dict(benefit=gain.round(7).tolist(),without_best=float(np.sort(gain)[:-1].mean()),
                    pooled={k:np.mean(v,axis=0).round(7).tolist() for k,v in means.items()})
    return out


if __name__=='__main__':
    data=[json.loads(x) for f in sys.argv[1:] for x in open(f)]
    print(json.dumps(check(data),indent=2,allow_nan=False))
