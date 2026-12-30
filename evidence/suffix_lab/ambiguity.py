"""Prove a length barrier for an already recorded failure. No refit of the screen."""
from .frontier import seek,query,retain,simulate
from .algebra import shortest
from .recheck import certificate
from .child import fresh
from lab.merge_transducer import compile_table,predict
import sys,json

def check_pair(pair,paid):
    if len(pair)!=2:raise ValueError('not a pair')
    c,d=pair
    # Verify carry semantics directly for every possible local argument.
    for g in pair:
        for m,row in enumerate(g['op']):
            for j,(b,k) in enumerate(row):
                assert b==(j+m)%2 and k==(j+m)//2
    assert c['rule']==0 and d['rule']==15
    def weights(g):
        return [sum(x<<i for i,x in enumerate(column)) for column in g['taps']]
    a,b=weights(c),weights(d)
    assert all(x+y==4097 for x,y in zip(a,b))
    assert all(g['graph'] is not None for g in pair)
    # Independent exact finite-state product check of shortest disagreement.
    w=shortest(c['graph'],d['graph'],13)
    assert w and len(w)==13
    forecasts=[predict(g['graph'],w) for g in pair]
    assert forecasts[0][:-1]==forecasts[1][:-1] and forecasts[0][-1]!=forecasts[1][-1]
    # Diagnostic only. No longer word is offered to the environment.
    checks=[]
    for g in pair:
        obj=compile_table(g['graph'])
        head=fresh(obj,paid,[])['head']
        checks.append(dict(states=len(g['graph']),head=head,
                           exact=certificate(5103,'shift',g['graph'],head)))
    return dict(weights=[a,b],witness=w,forecasts=forecasts,checks=checks)

def explain(case,record):
    data=[(tuple(w),tuple(y)) for w,y in case['paid'][:16]]
    s=seek(data)
    offer=query(s,[w for w,_ in data])
    assert json.loads(json.dumps(offer))==record['proposal']
    x,y=offer['word'],record['extra']
    t=retain(s,offer,x,y)
    assert not t['censored']
    assert query(t,[x])['status']=='unresolved'
    return check_pair(t['live'],data+[(x,y)])

if __name__=='__main__':
    with open(sys.argv[1]) as f,open(sys.argv[2]) as g:
        r=next(r for r in map(json.loads,f) if r['seed']==5103 and r['kind']=='shift')
        print(json.dumps(explain(r,json.load(g)),indent=1))
