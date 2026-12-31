"""Exhaustive phase checks and synthetic timing outside the registered panel."""
from itertools import product
from random import Random
from collections import Counter
from statistics import mean
from math import factorial,log2
from copy import deepcopy
import json
import resource
if __package__:
    from . import rival as a, test_rival as t
else:
    import rival as a
    import test_rival as t


def coarse():
    # First-star target names are immaterial to the counts. Explore
    # every answer pattern of each disjoint batch, retaining one example
    # for each count state. The state space may include impossible prefixes.
    states={}
    for yes in range(3):
        s=a.Star(range(27))
        s.receive([(3,0,(1,)),(3,0,(2,))],[True]*yes+[False]*(2-yes))
        states[yes]=s
    s=a.Star(range(27))
    s.receive([(3,0,(1,))],[False])
    states[3]=s
    traversed=0
    ends=set()
    for step in range(8):
        nxt={}
        for s in states.values():
            tests=s.ask(4*step,True)
            assert 1<=len(tests)<=4
            for result in product((False,True),repeat=len(tests)):
                traversed+=1
                v=deepcopy(s)
                if not v.receive(tests,result):
                    continue
                if v.done():
                    assert len(v.yes)==9 and len(v.no)==18
                    ends.add(step+1)
                else:
                    n,m,r=len(v.pool),len(v.pending),9-len(v.yes)
                    assert n+2*m<=32-4*(step+1)
                    nxt[n,m,r]=v
        states=nxt
    assert not states
    return dict(transitions=traversed,first_batches=sorted(ends))


def lower():
    layouts,tests,observed=a.catalog()
    counts=Counter()
    for k in range(280):
        ids=a.np.arange(280)
        for n in range(5):
            if len(ids)==1:
                break
            questions=a.lower_menu(ids,True,Counter())
            for j in questions:
                ids=ids[observed[ids,j]==observed[k,j]]
        assert len(ids)==1 and ids[0]==k
        counts[n]+=1
    return dict(direct_batches=sorted(counts.items()))


def recordings(seed):
    gen=Random(seed)
    for i in range(128):
        w=[[gen.randrange(8) for _ in a.WIRES]]
        for j in range(11):
            if i<64:
                w.append([gen.randrange(8) for _ in a.WIRES])
            else:
                w.append([max(0,min(7,v+gen.choice((-1,0,1)))) for v in w[-1]])
        yield w


def sample(mode):
    data=[]
    for i in range(24):
        tree=list(a.WIRES)
        Random(146201+i).shuffle(tree)
        paid,[(early,first),(late,last)]=t.fixture(mode,tree,i%2)
        hits=0
        for w in recordings(612045+i):
            z=t.plant(mode,tree,1,0,w)
            v=t.plant(mode,early['order'],1,0,w)
            hits+=sum(aa==bb for aa,bb in zip(z,v))
        data.append(dict(compatible=early['work']['compatible'],hits=hits,
                    by=late['work']['earliest_exact'],buy_cpu=paid,fit_cpu=max(first,last)))
    return dict(fixtures=len(data),mean_score_at_16=mean(d['hits'] for d in data)/1536,
                max_buy_cpu=max(d['buy_cpu'] for d in data),max_fit_cpu=max(d['fit_cpu'] for d in data),
                surviving_at_16=[d['compatible'] for d in data],exact_at=[d['by'] for d in data],
                hits_at_16=[d['hits'] for d in data])


def run():
    count=factorial(27)//6**13
    data=dict(tree_count=count,bits=log2(count),exact_upper_bound_16=2**54/count,
              coarse=coarse(),lower=lower(),drop=sample('drop'),carry=sample('carry'))
    data.update(process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return data


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
