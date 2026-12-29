"""Read public inverse histories. Never resample a world as a separate history."""
import json, math
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
names=['straight','bend','ripple']
arms=['live','repeat','simple','first','swapped','empty']
labels=[8,12,32]
def require(ok):
    if not ok: raise ValueError("invalid record")
def read():
    return [json.loads(line) for j in range(6) for line in (BASE/f'inverse_{j}.jsonl').read_text().splitlines()]
def validate(X):
    require([h['i'] for h in X]==list(range(94600,94624)))
    for h in X:
        require([t['shape'] for t in h['tests']]==names)
        require(h['ms']>=h['earlier']>=0 and h['setup']>=0)
        for t in h['tests']:
            require(set(t['out'])==set(arms) and len(t['old'])==3)
            require(all(math.isfinite(v) and v>=0 for v in t['old']))
            for name in ['live','repeat','simple']:
                a=t[name]
                require(a['fits']==27648 and len(a['trace'])==3)
                for z in a['trace']:
                    require(len(z['ids'])==len(z['loss'])==4 and 0<=z['knots']<=9)
                    require(all(0<=k<192 for k in z['ids']))
                    if name=='repeat': require(len(set(z['ids']))==len(set(z['loss']))==1)
                    if name=='simple': require(z['knots']==0)
            b=t['boundary']
            require(t['live']['trace'][-1]['knots']==len(b['centers'])==len(b['w'])-3)
            for v in t['out'].values():
                r=v['rows']
                require(len(r)==3 and r[0]['locked']==r[0]['loss'])
                for p in r:
                    require(len(p['ids'])==16 and all(type(k)==int and 0<=k<576 for k in p['ids']))
                    require(all(math.isfinite(p[k]) and p[k]>=0 for k in ['loss','locked']))
def report(X):
    validate(X)
    idx=np.random.default_rng(60317).integers(24,size=(10000,24))
    def contrast(d):
        if d.ndim>1: d=d.mean(axis=1)
        lo,hi=np.percentile(d[idx].mean(1),[2.5,97.5])
        omit=(d.sum()-d.max())/23
        return dict(mean=float(d.mean()),lo=float(lo),hi=float(hi),wins=int((d>0).sum()),omit_best=float(omit),passed=bool(lo>0 and omit>0))
    a={k:np.array([[[p['loss'] for p in t['out'][k]['rows']] for t in h['tests']] for h in X]) for k in arms}
    a['old']=np.array([[t['old'] for t in h['tests']] for h in X])
    a['locked']=np.array([[[p['locked'] for p in t['out']['live']['rows']] for t in h['tests']] for h in X])
    def group(a):
        x=a['live']
        return dict(means={k:v.mean((0,1)).tolist() for k,v in a.items()},
            gains={k:[contrast((v-x)[:,:,l]) for l in range(3)] for k,v in a.items() if k!='live'},
            change_in_lead_8_to_32={k:contrast((v-x)[:,:,2]-(v-x)[:,:,0]) for k,v in a.items() if k!='live'},
            worse_with_more=[int((x[:,:,j]>x[:,:,j-1]).sum()) for j in [1,2]],
            learning=[contrast(x[:,:,0]-x[:,:,j]) for j in [1,2]],
            median=np.median(x,axis=(0,1)).tolist())
    main=group(a)
    worst=sorted([(float(a['live'][i,j,1]-a['old'][i,j,1]),94600+i,names[j]) for i in range(24) for j in range(3)],reverse=True)
    return dict(overall=main,distinct=all(main['gains'][k][1]['passed'] for k in ['old','repeat','empty','swapped']),
        by_shape={k:group({s:v[:,j:j+1] for s,v in a.items()}) for j,k in enumerate(names)},
        worst=worst[:6],best=worst[-6:],absent=[h['i'] for h in X if not h['tests'][0]['hasSplit']],
        ms={k:sum(h[k] for h in X) for k in ['ms','setup','earlier']},
        practice_ms=np.sum([t['ms'] for h in X for t in h['tests']],axis=0).tolist(),
        evaluation_ms={k:sum(t['out'][k]['ms'] for h in X for t in h['tests']) for k in arms})
if __name__=='__main__': print(json.dumps(report(read()),indent=1,allow_nan=False))
