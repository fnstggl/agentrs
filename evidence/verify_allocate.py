"""Independent accounting of decisions and outcomes. Does not run allocation code."""
import copy
import itertools
import json
from pathlib import Path
import math

BASE=Path(__file__).parent


def rebuild(h,weights):
    values=[]
    tie=h['tie']
    for q in h['rows']:
        z=q.get('extension',q)
        a,b,e=z['trace'][0]
        c,d=z['trace'][1][:2]
        y=a-e
        magnitudes=[e,b-y,a-b,c-d,b,d,y,c-b]
        score=sum(w*math.log1p(10*abs(v)) for w,v in zip(weights,magnitudes))
        values.append((score,abs(c-d),z['loss'][1],z['loss'][4]))
    def two(k):
        return sorted(range(4),key=lambda j:(-values[j][k],tie[j]))[:2]
    def cost(ids):
        return sum(v[3 if j in ids else 2] for j,v in enumerate(values))/4
    funded=two(0)
    assert {j for j,q in enumerate(h['rows']) if len(q['ids'])==4}==set(funded)
    options=[cost(ids) for ids in itertools.combinations(range(4),2)]
    return dict(learned=cost(funded),next_split=cost(two(1)),random=sum(options)/6,oracle=min(options))


def check():
    from audit_allocate import recover,read
    from allocate_live import ORIGIN_ALLOC,worlds
    source=read([BASE/'allocate.jsonl'])
    lock=json.loads((BASE/'allocate_lock.json').read_text())
    recovered=[rebuild(h,lock['weights']) for h in source]
    public=json.loads((BASE/'allocate_results.json').read_text())
    estimates={k:sum(r[k] for r in recovered)/len(source) for k in recovered[0]}
    for k,v in estimates.items():
        assert abs(v-public['terminal'][k])<1.e-10
    def replies(data):
        n=0
        for i,h in enumerate(data):
            _,targets,_=worlds(ORIGIN_ALLOC,i)
            for row,(_,y) in zip(h['rows'],targets):
                z=row.get('extension',row)
                for j,(a,b,e) in zip(z['ids'],z['trace']):
                    assert abs(a-e-float(y[j+8]))<2.e-6
                    n+=1
        assert n==256
        return n
    counts=replies(source)
    caught=[]
    for case in ('duplicate_history','wrong_forecast','paid_twice','altered_future','nonfinite','changed_action'):
        bad=copy.deepcopy(source)
        item=bad[0]['rows'][0]
        q=item.get('extension',item)
        if case=='duplicate_history':
            bad[0]=bad[1]
        if case=='wrong_forecast':
            bad[0]['view'][0][0]+=.25
        if case=='paid_twice':
            q['ids'][1]=q['ids'][0]
        if case=='altered_future':
            q['trace'][3][2]+=1
        if case=='nonfinite':
            q['loss'][-1]=float('nan')
        if case=='changed_action':
            bad[0]['fund'][0]=not bad[0]['fund'][0]
        try:
            recover(bad,lock)
            replies(bad)
        except (AssertionError,ValueError):
            caught.append(case)
        else:
            raise AssertionError(case)
    return dict(rebuilt=estimates,checked_replies=counts,rejected=caught)


if __name__=='__main__':
    print(json.dumps(check(),indent=1))
