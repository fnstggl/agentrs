"""Reader independent of the solver. Paired units are complete histories."""
import json,sys
from pathlib import Path
import numpy as np


def get(files):
    return [json.loads(line) for p in files for line in Path(p).read_text().splitlines()]


def check(data,banks):
    assert [r['i'] for r in data]==[b['i'] for b in banks]==list(range(20))
    assert [b['seed'] for b in banks]==[11871300+3000*j for j in range(20)]
    arms=('live','replay','neutral','fixed')
    outputs=('anchor','offered','top','quantile','single')
    for h in data:
        assert len(h['rows'])==4
        for field in ('counts','replayed'):
            z=np.array(h[field])
            assert z.shape==(2,2,2) and abs(z.sum()-12)<1.e-4 and z.min()>=0
        for row in h['rows']:
            assert set(row)==set(arms)
            assert row['live']['ids']==row['fixed']['ids']
            for k in outputs:
                assert row['neutral']['loss'][k][0]==row['fixed']['loss'][k][0]
            for v in row.values():
                assert v['fits']==143200 and len(v['ids'])==len(set(v['ids']))==4
                assert all(type(i) is int and 0<=i<48 for i in v['ids'])
                assert len(v['forecast'])==4 and set(v['loss'])==set(outputs)
                assert len(v['distinct'])==5 and all(1<=d<=8 for d in v['distinct'])
                a=np.array(list(v['loss'].values()))
                assert a.shape==(5,5) and np.isfinite(a).all() and a.min()>=0
                assert np.isfinite(v['held']) and v['held']>=0


def summarize(data,banks):
    check(data,banks)
    indices=np.random.default_rng(233).integers(20,size=(5000,20))
    def ci(z):
        assert z.shape==(20,)
        return [float(z.mean()),*np.quantile(z[indices].mean(1),[.025,.975]).tolist()]
    def collect(f):
        return np.array([[f(v) for v in h['rows']] for h in data])
    curves={k:collect(lambda v:v['live']['loss'][k]) for k in ('anchor','single','offered','quantile','top')}
    for m in ('fixed','neutral','replay'):
        curves[m]=collect(lambda v:v[m]['loss']['anchor'])
    curves['neutral_single']=collect(lambda v:v['neutral']['loss']['single'])
    scores={}
    ref=curves['anchor']
    for k,a in curves.items():
        d=a-ref
        z=d.mean((1,2))
        threshold=(a<=.1)
        first=np.where(threshold.any(2),threshold.argmax(2)+8,13)
        omitted=float(np.sort(z)[:-1].mean())
        broken=d[:,1::2].mean((1,2))
        scores[k]=dict(mse=a.mean((0,1)).tolist(),avg=float(a.mean()),
                       gain=ci(z),matched=ci(d[:,::2].mean((1,2))),broken=ci(broken),
                       by_size=[ci(g) for g in d.mean(1).T],without_best=omitted,
                       growth=ci(d[:,:,4].mean(1)-d[:,:,0].mean(1)),wins=int((z>0).sum()),
                       first_crossings=[int((first==n).sum()) for n in range(8,14)],
                       failures=int((first==13).sum()),above_at_end=int((~threshold[:,:,4]).sum()),
                       ok=ci(z)[1]>0 and omitted>0 and float(broken.mean())>=-.01)
    ok=lambda keys:all(scores[k]['ok'] for k in keys)
    return dict(scores=scores,committee=ok(['single','top']),
                anchor=ok(['single','top','quantile','offered']),transfer=ok(['neutral','replay']),
                held_gap=ci((collect(lambda v:v['live']['held'])-ref[:,:,-1]).mean(1)),
                distinct=collect(lambda v:v['live']['distinct']).mean((0,1)).tolist(),
                different_order=int(np.any(collect(lambda v:v['live']['ids'])!=collect(lambda v:v['neutral']['ids']),2).sum()),
                bank_cpu=sum(v['cpu'] for v in banks),trial_cpu=sum(v['cpu'] for v in data),
                prior_cpu=sum(v['prior_cpu'] for v in data),
                times={k:{m:float(collect(lambda v:v[k][m]).sum()) for m in ['cpu','grade_cpu','fits']}
                       for k in ('live','fixed','neutral','replay')})


if __name__=='__main__':
    print(json.dumps(summarize(get(sys.argv[1:]),get([Path(__file__).with_name('compact_banks.jsonl')])),indent=1,allow_nan=False))
