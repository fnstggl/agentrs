"""Synthesize a missing internal Boolean variable from conflicting observations.
Only the learner sees this code. No generator imports or task labels.
"""
from collections import Counter
from itertools import combinations
from random import Random
from .relay import (Search, probe, run, traces, shortcut, signature, table, orbit)


def contexts():
    for left in combinations(range(8),3):
        remaining=[i for i in range(8) if i not in left]
        for a,b in combinations(remaining,2):
            yield left,a,b,bytes(sum(((c>>i)&1)<<j for j,i in enumerate(
                [*reversed(left),b,a])) for c in range(256))


# A hypothesis about a separation, not a list of devices.
SPLITS=tuple(contexts())


def colorings(zero,one):
    """Find all binary partitions of eight local settings.
    Opposite observed answers at fixed outside context imply opposite colors.
    Unobserved settings can be in either block. Quotient global inversion.
    """
    adjacent=[0]*8
    for z,o in zip(zero,one):
        if z&o:
            return
        for j in range(8):
            if (z>>j)&1:
                adjacent[j]|=o
            if (o>>j)&1:
                adjacent[j]|=z
    done=0
    choices=[0]
    for start in range(8):
        if done>>start&1:
            continue
        pending=1<<start
        x=y=0
        while pending:
            v=pending&-pending
            pending^=v
            if done&v:
                continue
            done|=v
            if not (x|y)&v:
                x|=v
            near=adjacent[v.bit_length()-1]
            if x&v:
                y|=near
            else:
                x|=near
            if x&y:
                return
            pending|=near&~done
        choices=[m|block for m in choices for block in ((y,) if start==0 else (x,y))]
    yield from choices


def invent(seen,bill):
    """Induce two interacting functions, binding both using observed constraints.
    The root consumes the new variable and two additional inputs.
    """
    for left,a,b,addresses in SPLITS:
        bill['splits']+=1
        z,o=[0]*4,[0]*4
        for count,(c,v) in enumerate(seen.items(),1):
            address=addresses[c]
            y=address>>3
            u=1<<(address&7)
            (o if v else z)[y]|=u
            if z[y]&o[y]:
                break
        else:
            for m in colorings(z,o):
                bill['partitions']+=1
                t=free=0
                for j in range(8):
                    take=m if j>=4 else 255-m
                    if take&o[j%4]:
                        t|=1<<j
                    elif not take&z[j%4]:
                        free|=1<<j
                sub=free
                while True:
                    g=[t|sub,[m,*left],a,b]
                    bill['generated']+=1
                    yield g
                    if not sub:
                        break
                    sub=(sub-1)&free
        bill['split_checks']+=count if seen else 0


def induced(records,work):
    variants={}
    for g in invent(dict(traces(records)),work):
        variants.setdefault(table(g),g)
    return variants


def acquire(bank,prefix,ask,seed,mode='grow',fee=1):
    """Working memory includes the surviving circuits and their forecasts.
    'plain' never invents missing factors. 'blind' cannot update the buyer.
    Stopped paths never consult the device. A separate host may refit later.
    """
    data=list(prefix)
    rng=Random(seed)
    events=[]
    if shortcut(data):
        return 0,events,{'shortcut':1},0,1,{}
    s=Search(bank).update(data)
    prior=s.programs()
    full=dict(prior)
    if mode!='plain':
        full.update({t:g for t,g in induced(data,s.work).items() if t not in prior})
    initial=s.pick(prior or full)
    snapshot=full.copy()
    for step in range(8):
        choice,rec=probe(snapshot if mode=='blind' else full,step,Random(f'offers-{seed}/{step}'),fee,mode=='cut')
        rec.update(prefix=signature(data),choice=choice,prior_count=len(prior))
        if choice is None:
            break
        events.append(rec)
        w=rec['word']
        reply=ask(w)
        data.append((w,reply))
        obs=list(zip(run(w),reply,strict=True))
        s.work['filter_bound']+=len(full)*len(w)
        full={t:g for t,g in full.items() if all((t>>x)&1==v for x,v in obs)}
        prior={t:g for t,g in full.items() if t in prior}
    # Search.pick uses seen for the no-change hypothesis only.
    s.seen=dict(traces(data))
    g=s.pick(prior or full)
    rand=rng.choice(list(full.values())) if full else 0
    return g,events,dict(s.work),initial,len(full),dict(random=rand,
           survived=bool(prior),invented=bool(full and not prior))


def restart(bank,data):
    """Same prior, same grammar, no precomputed target-specific search state."""
    if shortcut(data):
        return 0,{'shortcut':1,'support':1},0,0
    s=Search(bank).update(data)
    existing=s.programs()
    extended=induced(data,s.work)
    g=s.pick(existing or extended)
    return g,dict(s.work,support=len(existing or extended)),s.pick(existing),s.pick(extended)
