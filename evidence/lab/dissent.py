"""D05. Propose a prospective challenge, with no callback for the answer."""
from itertools import product
from .propose import edit
from .posterior import predict,signature
from .graph import check
from .cost import Meter


def challenge(survivors,past,meter,limit=32,horizon=3):
    check(len(survivors)>0 and 0<horizon<=5)
    def run(m,w):
        meter.add('deployment',simulations=len(w),calls=1)
        return predict(m,w)
    evidence=[(tuple(w),tuple(y)) for w,y in past]
    wrong=[]
    used=set()
    for w,y in evidence:
        used.update(w[:i+1] for i in range(len(w)))
        forecasts={run(m,w) for m in survivors}
        if len(forecasts)==1 and y not in forecasts:
            wrong.append((w,y))
    if not wrong:
        return None
    known={signature(m) for m in survivors}
    attempted=[]
    for event in edit(survivors[0],wrong,Meter(),limit):
        c=event['candidate']
        attempted.append(event['tokens'])
        if c is None:
            meter.add('deployment',calls=1,proposals=1,rejected=1)
            continue
        key=signature(c)
        if key in known or any(run(c,w)!=y for w,y in evidence):
            meter.add('deployment',calls=1,proposals=1,rejected=1)
            continue
        known.add(key)
        for length in range(1,horizon+1):
            for w in product(range(4),repeat=length):
                if w in used:
                    continue
                old={run(m,w) for m in survivors}
                if len(old)!=1:
                    continue
                previous=old.pop()
                forecast=run(c,w)
                if previous[-1]!=forecast[-1]:
                    meter.add('deployment',calls=1,proposals=1)
                    return dict(candidate=c,attempted=attempted,probe=w,incumbent=previous,forecast=forecast)
        meter.add('deployment',calls=1,proposals=1,rejected=1)
    return None
