"""Read the locked focus panel and bootstrap whole histories."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).parent
KEYS=['coarse','global','standard','live']

def read():
    return [json.loads(s) for j in range(8) for s in (ROOT/f'focus_{j}.jsonl').read_text().splitlines()]

def verify(data):
    assert [d['i'] for d in data]==list(range(91300,91332))
    for d in data:
        assert len(d['trace'])==4 and [r['j'] for r in d['rows']]==[0,1,2]
        for trial in d['trace']+[r['trace'] for r in d['rows']]:
            assert len(trial)==4
            for q in trial:
                assert len(q['x'])==4 and max(map(abs,q['x']))<=1 and np.isfinite(q['x']).all()
                assert np.isfinite([q[k] for k in ('mu','between','within','spread','reply')]).all()
                assert q['spread']==q['between']+q['within']
        for r in d['rows']:
            assert len(r['scores'])==2
            for row in r['scores']:
                assert set(row['loss'])==set(row['trees'])==set(KEYS)
                for k in KEYS:
                    assert 0<=row['loss'][k]<np.inf and len(row['trees'][k])==16
                    assert all(type(i)==int and 0<=i<576 for i in row['trees'][k])
                for k,key in [('live','mixed'),('standard','top')]:
                    assert len(set(row[key]))==len(row[key])==16
                    assert set(row['trees'][k])<=set(row[key])
                assert row['mixed'][:8]==row['top'][:8]

def analyze(data):
    verify(data)
    ix=np.random.default_rng(73629).integers(32,size=(10000,32))
    def stat(v):
        x=v.mean(1)
        a,b=np.quantile(x[ix].mean(1),[.025,.975])
        omit=np.sort(x)[:-1].mean()
        return dict(gain=x.mean(),lo=a,hi=b,omit=omit,win=int((x>0).sum()),pass_test=bool(a>0 and omit>0))
    def metrics(d):
        out={}
        for k,v in d.items():
            out[k]=dict(loss=v.mean(),median=np.median(v),over_point_one=int((v>.1).sum()))
        for k in ('live','standard'):
            out[k]['gain']={b:stat(v-d[k]) for b,v in d.items() if b!=k}
        return out
    X={k:np.array([[[s['loss'][k] for s in r['scores']] for r in d['rows']] for d in data]) for k in KEYS}
    out={}
    for name,sl in [('all',slice(3)),('aligned',slice(2)),('reversed',slice(2,3))]:
        out[name]={str(n):metrics({k:v[:,sl,j] for k,v in X.items()}) for j,n in enumerate([12,32])}
        out[name]['reduction']={k:stat(v[:,sl,0]-v[:,sl,1]) for k,v in X.items()}
    for k in ('live','standard'):
        out[k+'_passes']=all(out['all']['32'][k]['gain'][b]['pass_test'] for b in ['global','coarse'])
    out['robust']=out['live_passes'] and out['all']['32']['live']['gain']['standard']['pass_test']
    out['sec']=sum(d['ms'] for d in data)/1000
    out['agreement']=[]
    for j in range(2):
        S=[r['scores'][j] for d in data for r in d['rows']]
        out['agreement'].append(dict(same_set=sum(set(v['mixed'])==set(v['top']) for v in S),
           same_tree_order=sum(v['trees']['standard']==v['trees']['live'] for v in S),
           same_loss=sum(v['loss']['standard']==v['loss']['live'] for v in S)))
    for k in ('coarse','global'):
        gains=sorted([float(g),91300+i,j] for (i,j),g in np.ndenumerate(X[k][:,:,1]-X['live'][:,:,1]))
        out[k+'_extremes']=gains[:3]+gains[-3:]
    return out

if __name__=='__main__':
    print(json.dumps(analyze(read()),indent=1,allow_nan=False))
