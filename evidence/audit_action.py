"""Arm reconstruction and paired analysis from released costs. No model calls."""
import copy
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).parent
BUYERS=('learned','product','variance','shuffled')


def read(prefix,n):
    return [json.loads(z) for j in range(n) for z in (BASE/f'{prefix}_{j}.jsonl').read_text().splitlines()]


def analyze(data):
    assert len(data)==20
    for i,h in enumerate(data):
        assert h['i']==i and h['seed']==31419000+i and len(h['rows'])==4
        assert np.isfinite(h['prep']) and h['prep']>0
        for j,r in enumerate(h['rows']):
            assert set(r['ids'])==set(BUYERS)
            assert all(type(v) is int and 0<=v<48 for v in r['ids'].values())
            assert np.shape(r['loss'])==(48,) and np.isfinite(r['loss']).all() and min(r['loss'])>=0
            assert 0<=r['initial']<np.inf and 0<=r['actual']<np.inf
            assert np.shape(r['forecast'])==(3,) and np.isfinite(r['forecast']).all()
            assert np.shape(r['cpu'])==(3,) and np.isfinite(r['cpu']).all() and min(r['cpu'])>=0
            assert abs(r['loss'][r['ids']['learned']]-r['actual'])<1.e-5
            if i%4==j:
                assert abs(r['loss'][r['ids']['product']]-r['check'])<1.e-5
            else:
                assert r['check'] is None
    def get(fn):
        return np.array([[fn(item) for item in h['rows']] for h in data])
    p=get(lambda r:r['loss'])
    initial=get(lambda r:r['initial'])
    ids={k:get(lambda r:r['ids'][k]) for k in BUYERS}
    scores={k:np.take_along_axis(p,a[:,:,None],axis=2)[:,:,0] for k,a in ids.items()}
    live=get(lambda r:r['actual'])
    diff=float(abs(scores['learned']-live).max())
    # Use the exact same potential-outcomes table on both sides of each contrast.
    scores.update(random=p.mean(2),oracle=p.min(2),stop=initial)
    ix=np.random.default_rng(6571).integers(20,size=(10000,20))
    def stat(d):
        a=d.reshape(20,-1).mean(1)
        lo,hi=np.quantile(a[ix].mean(1),[.025,.975])
        omit=float(np.sort(a)[:-1].mean())
        return dict(mean=float(a.mean()),low=float(lo),high=float(hi),omit_best=omit,
                    wins=int((a>0).sum()),passed=bool(lo>0 and omit>0))
    gains={k:stat(v-scores['learned']) for k,v in scores.items() if k!='learned'}
    required=('product','variance','random','shuffled')
    return dict(promote=all(gains[k]['passed'] for k in required),
                mean={k:float(v.mean()) for k,v in scores.items()},gain=gains,
                over_random={k:stat(scores['random']-v) for k,v in scores.items() if k in BUYERS},
                above_initial={k:int((v>initial).sum()) for k,v in scores.items() if k in BUYERS},
                harm_above_point_one={k:int((v>initial+.1).sum()) for k,v in scores.items() if k in BUYERS},
                different={k:int((a!=ids['learned']).sum()) for k,a in ids.items()},
                rank_fraction={k:float(((p>v[:,:,None])+.5*(p==v[:,:,None])).mean()) for k,v in scores.items() if k in BUYERS},
                by_shape={k:[float(v[:,:2].mean()),float(v[:,2].mean()),float(v[:,3].mean())] for k,v in scores.items()},
                max_error=diff,live_mean=float(live.mean()),cpu=get(lambda r:r['cpu']).sum((0,1)).tolist(),
                prep=sum(h['prep'] for h in data),practice_fits=20*8*26880,
                fits=dict(live=80*140096,controls=20*140096,reconstruction=80*48*4000,
                          fresh_readouts=100*16),replies=dict(live=80,controls=20,diagnostics=80*48))


def training():
    data=read('action_archive',8)
    rules=json.loads((BASE/'action_rule.json').read_text())
    assert [h['i'] for h in data]==list(range(16))
    cases=[q for h in data for q in h['cases']]
    x,y=[np.array([q[k] for q in cases]) for k in ('x','loss')]
    assert x.shape==(64,48,12) and y.shape==(64,48)
    for key in ('correct','shuffled'):
        idx=(x@np.array(rules[key]['policy'])).argmax(1)
        assert abs(y[np.arange(64),idx].mean()-rules[key]['inside'])<1.e-6
    for k,j in [('product',0),('variance',2)]:
        assert abs(y[np.arange(64),x[:,:,j].argmax(1)].mean()-rules[k])<1.e-6
    assert abs(y.mean()-rules['random'])<1.e-6
    return dict(offers=y.size,contexts=len(cases),prep_fits=16*8*26880,fits=64*(140096+48*4000),
                fresh_readouts=64*16,cpu=rules['cpu_research']+rules['cpu_train'])


if __name__=='__main__':
    data=read('action_panel',2)
    print(json.dumps(dict(training=training(),**analyze(data)),indent=1,allow_nan=False))
