"""Locked assessment of sequential queries. Higher gain means lower loss for project."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).parent
ARMS=['project','variance','coarse','random','masked']
SCORES=['eight','twelve','locked','end']

def read():
    return [json.loads(s) for i in range(6) for s in (ROOT/f'aim_{i}.jsonl').read_text().splitlines()]

def verify(data):
    assert [h['i'] for h in data]==list(range(92400,92424))
    for d in data:
        assert len(d['tests'])==2 and len(d['trace'])==4
        for t in d['tests']:
            assert set(t)==set(ARMS)
            for k,v in t.items():
                assert all(0<=v[j]<np.inf for j in SCORES)
                assert v['eight']==t['project']['eight']
                assert len(v['trace'])==4 and v['features']>0 and v['ms']>0
                for q in v['trace']:
                    assert 0<=q['k']<96 and type(q['k'])==int
                    assert len(q['x'])==4 and np.isfinite(q['x']).all() and max(map(abs,q['x']))<=1
                    assert np.isfinite([q['mu'],q['variance'],q['projected'],q['reply']]).all()
                    assert min(q['variance'],q['projected'])>=0
                    assert q['merit']==(q['projected'] if k in ['project','masked'] else q['variance'] if k!='random' else 0)
                    if k=='random': assert q['k']==0
            assert t['masked']['trace'][0]==t['project']['trace'][0]
            if [q['k'] for q in t['masked']['trace']]==[q['k'] for q in t['project']['trace']]:
                assert t['masked']['twelve']==t['project']['twelve']
        assert [q['x'] for q in d['tests'][0]['random']['trace']]==[q['x'] for q in d['tests'][1]['random']['trace']]

def analyze(data):
    verify(data)
    ix=np.random.default_rng(61743).integers(24,size=(10000,24))
    def stat(d):
        lo,hi=np.quantile(d[ix].mean(1),[.025,.975])
        omit=np.sort(d)[:-1].mean()
        return dict(gain=d.mean(),lo=lo,hi=hi,omit=omit,wins=int((d>0).sum()),passed=bool(lo>0 and omit>0))
    res={}
    for j,name in enumerate(('aligned','curved')):
        rows=[d['tests'][j] for d in data]
        get=lambda k,a: np.array([t[k][a] for t in rows])
        base=get('project','twelve')
        acts=lambda k: np.array([[q['k'] for q in t[k]['trace']] for t in rows])
        block={}
        for k in ARMS:
            gap=get(k,'twelve')-base
            block[k]=dict(mean={a:get(k,a).mean() for a in SCORES},
                at12=stat(gap),at32=stat(get(k,'end')-get('project','end')),
                revision=stat(get(k,'locked')-get(k,'twelve')),
                improvement=stat(get(k,'eight')-get(k,'twelve')),
                worse=int((get(k,'eight')<get(k,'twelve')).sum()),
                different=int((acts(k)!=acts('project')).any(1).sum()),
                min_gain=[int(gap.argmin()+92400),gap.min()],max_gain=[int(gap.argmax()+92400),gap.max()],
                over_random=stat(get('random','twelve')-get(k,'twelve')),
                median=np.median(get(k,'twelve')),ms=int(get(k,'ms').sum()),dense_features=int(get(k,'features').sum()))
        res[name]=block
    res['promote']=all(res['curved'][k]['at12']['passed'] for k in ARMS[1:])
    res['sec']=sum(d['ms'] for d in data)/1000
    res['change_in_harm']=stat(np.array([(h['tests'][1]['project']['twelve']-h['tests'][1]['random']['twelve'])-
                (h['tests'][0]['project']['twelve']-h['tests'][0]['random']['twelve']) for h in data]))
    return res
if __name__=='__main__':
    print(json.dumps(analyze(read()),indent=1,allow_nan=False))
