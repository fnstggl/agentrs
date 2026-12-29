"""A separate reader for the one-question test. No imports from AgentRS."""
from pathlib import Path
import json, math, statistics as st


root=Path(__file__).parent


def read():
    data=[json.loads(s) for f in sorted(root.glob('belief_?.jsonl')) for s in f.read_text().splitlines()]
    banks=[json.loads(s) for s in (root/'belief_banks.jsonl').read_text().splitlines()]
    scores=json.loads((root/'belief_scores.json').read_text())
    assert len(banks)==len(data)==16
    losses={k:[] for k in ('before','conditional','product','variance','held','reopened','random','hindsight')}
    selected=[]
    forecast=[]
    error=[]
    for i,(b,ref) in enumerate(zip(data,banks)):
        assert b['i']==ref['i']==i and ref['seed']==9552000+i*3000 and len(b['rows'])==4
        for r in b['rows']:
            vals=r['outcomes']
            assert len(vals)==48 and all(math.isfinite(v) and v>=0 for v in vals)
            assert set(r['selected'])=={'conditional','product','variance'}
            selected.append(r['selected'])
            forecast.append(r['forecast'])
            for k,idx in r['selected'].items():
                assert type(idx) is int and 0<=idx<48
                losses[k].append(vals[idx])
            for k in ('before','held','reopened'):
                assert math.isfinite(r[k]) and r[k]>=0
                losses[k].append(r[k])
            losses['random'].append(st.mean(vals))
            losses['hindsight'].append(min(vals))
            error.append(abs(r['actual']-losses['conditional'][-1]))
    assert max(error)<2.e-5
    def contrast(a,b):
        gaps=[x-y for x,y in zip(losses[a],losses[b])]
        d=[st.mean(gaps[i:i+4]) for i in range(0,64,4)]
        amount=st.mean(d)
        radius=2.13145*st.stdev(d)/4
        return dict(mean=amount,history_means=d,paired_t15=[amount-radius,amount+radius],
                    wins=sum(v>0 for v in d),without_best=st.mean(sorted(d)[:-1]))
    checks=[]
    full=scores['all']
    for k in ('product','variance','reopened','held','before'):
        c=contrast(k,'conditional')
        assert abs(c['mean']-full[k]['gain'][0])<1.e-6 and c['wins']==full[k]['wins']
        assert abs(c['without_best']-full[k]['without_best'])<1.e-6
        if k in ('product','variance','reopened'):
            checks.append(c['without_best']>0 and full[k]['gain'][1]>0)
    assert all(checks)==scores['promote']
    stats={}
    for k,v in losses.items():
        stats[k]=dict(mean=st.mean(v),median=st.median(v),improved=sum(x<y for x,y in zip(v,losses['before'])),
                      above_point_one=sum(x>.1 for x in v))
    return dict(stats=stats,bank_cpu=sum(b['cpu'] for b in banks),max_live_error=max(error),
                actions_changed={k:sum(j[k]!=j['conditional'] for j in selected) for k in ['variance','product']},
                optimistic=sum(p<q for p,q in zip(forecast,losses['conditional'])),
                forecast_mae=st.mean(abs(p-q) for p,q in zip(forecast,losses['conditional'])),
                checks={a+' minus '+b:contrast(a,b) for a,b in [('product','conditional'),
                    ('variance','conditional'),('reopened','conditional'),('product','reopened'),
                    ('held','conditional'),('before','conditional'),('random','conditional')]})


if __name__=='__main__':
    print(json.dumps(read(),indent=1))
