"""Validate simulated and diagnostic choices from published measurements."""
from pathlib import Path
import json,statistics as st,math


def check():
    home=Path(__file__).parent
    load=lambda n:json.loads((home/(n+'.json')).read_text())
    table=[json.loads(l) for p in sorted(home.glob('consequence_?.jsonl')) for l in p.read_text().splitlines()]
    actual=load('imagine_live')
    cond=load('imagined_condition')
    replay=load('imagined_precise')
    roster=[table,actual['records'],cond['records'],replay['data']]
    assert all([b['i'] for b in d]==list(range(16)) for d in roster)
    assert replay['summary']['max_error']==0
    means={}
    def add(k,x):
        assert math.isfinite(x)
        means.setdefault(k,[]).append(x)
    for original,live,weights,precise in zip(*roster):
        assert all(len(z)==4 for z in (original['rows'],live['rows'],weights['decisions'],precise['rows']))
        for before,q,v,test in zip(original['rows'],live['rows'],weights['decisions'],precise['rows']):
            assert len(v)==5 and v[0]==test['ids']['true_replies']
            assert len(before['loss'])==48
            def grade(j):
                assert isinstance(j,int) and 0<=j<48
                return before['loss'][j]
            for label,j in test['ids'].items():
                add('factor_'+label,grade(j))
            for j,k in enumerate(('sample','full_prior','reweight','refit','improvement')):
                add('condition_'+k,grade(v[j]))
            assert q['fits']==2304000 and abs(grade(q['action'])-q['actual'])<2e-5
            add('live',grade(q['action']))
            add('predicted',q['expected'])
            add('variance',grade(before['controls']['variance']))
            add('product',grade(before['controls']['product']))
    for k in replay['summary']:
        if 'factor_'+k in means:
            assert abs(st.mean(means['factor_'+k])-replay['summary'][k]['loss'])<1.e-7
    for k in cond['summary']:
        if 'condition_'+k in means:
            assert abs(st.mean(means['condition_'+k])-cond['summary'][k]['loss'])<1.e-7
    assert abs(st.mean(means['live'])-actual['summary']['mse'])<2.e-5
    gaps=[v-p for v,p in zip(means['live'],means['predicted'])]
    d=[(x-y) for x,y in zip(means['factor_simulated'],means['live'])]
    hist=[st.mean(d[j:j+4]) for j in range(0,64,4)]
    return dict(means={k:st.mean(v) for k,v in means.items()},
                mean_absolute_forecast_error=st.mean(map(abs,gaps)),
                optimistic=sum(x>0 for x in gaps),
                history_gains=hist,largest_effect=max(hist),smallest_effect=min(hist))


if __name__=='__main__':
    print(json.dumps(check(),indent=1))
