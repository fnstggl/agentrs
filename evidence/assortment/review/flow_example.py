"""Synthetic compatibility and quality checks of the flow contender."""
from collections import Counter
from hashlib import sha256
import json
from math import comb,fsum
import sys
import time
import numpy as np
if __package__:
    from . import choice_math as cm
    try:
        from . import flow
    except ImportError:
        from .. import flow
else:
    import choice_math as cm,flow


def responder(rows,rotation,sticky):
    def ask(w):
        cm.check(len(w)==3 and all(type(j) is int and 1<=j<=255 for j in w))
        h=cm.answer(rows,w,sticky)
        return h[-rotation:]+h[:-rotation]
    return ask


def quality(actual,chosen):
    # Exact expectation over the two fresh final-mask laws.
    err=Counter()
    changed=0
    for s in range(1,256):
        a=cm.answer(actual,[s])
        b=cm.answer(chosen,[s])
        loss=sum(abs(x-y) for x,y in zip(a,b))
        err[s.bit_count()]+=loss
        changed+=loss>0
    small=1-fsum(err[w]/comb(8,w) for w in (2,3,4))/36
    general=1-sum(err.values())/(12*255)
    return (small+general)/2,small,general,changed


def trial(data,c,sticky=False):
    ask=responder(data,c,sticky)
    t=time.process_time()
    tape=flow.buyer(ask)
    elapsed=[time.process_time()-t]
    cm.check(tape['work']['sticky']==sticky and len(tape['events'])==32
             and tape['y']==[ask(x) for x in tape['x']])
    entries={}
    for n in (16,32):
        x,y=(tape[k][:n] for k in ('x','y'))
        t=time.process_time()
        answer,log=flow.solve(x,y)
        elapsed.append(time.process_time()-t)
        cm.check(sticky==(answer is None))
        if answer is not None:
            mechanism,ranking=answer
            cm.check(mechanism==0 and len(ranking)==6 and log['posterior'] and
                     all(sorted(row)==list(range(8)) for row in ranking))
            reply=responder(ranking,c,False)
            cm.check(y==[reply(w) for w in x])
            score,small,uniform,changed=quality(data,ranking)
            cm.check(log['expected']<=log['bayes_bound']+1.e-12)
            entries[n]=dict(score=score,small=small,uniform=uniform,
                            expected=log['expected'],bound=log['bayes_bound'],
                            matched_bound=log['bayes_bound']-log['expected']<1.e-12,
                            complete=log['complete'],changed=changed,exact=not changed)
    return tape,entries,elapsed


def run(n=256):
    seed=760382388
    rng=np.random.default_rng(seed)
    cells={16:[],32:[]}
    checksum=sha256()
    costs=[]
    for i in range(n):
        data=[rng.permutation(8).tolist() for _ in range(6)]
        c=int(rng.integers(8))
        tape,result,elapsed=trial(data,c)
        for key,cell in result.items():
            cells[key].append(cell)
        costs.append(elapsed)
        checksum.update(json.dumps(tape,sort_keys=True,separators=(',',':')).encode())
    print('Maximum buyer, fit16, fit32 CPU seconds',np.max(costs,axis=0),file=sys.stderr)
    report={k:{a:fsum(row[a] for row in v)/len(v) for a in v[0]} for k,v in cells.items()}
    return dict(seed=seed,n=n,buyer=checksum.hexdigest(),means=report)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
