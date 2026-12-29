"""Evaluation devices and informed analytic comparator. No learner dependency on this file."""
from random import Random
import numpy as np
from word_exact import _materialize,_queue
from itertools import product,permutations
from grow_model import codes
from word_agent import deploy_from_arrays


def wiring(seed):
    r=Random(seed)
    return r.sample(range(4),4),r.sample(range(4),4)


def job(n,spill,pop,turn,end,buttons,lights):
    def op(q,a):
        cmd=buttons[a]
        if cmd<=1:
            if len(q)==n and not spill:return q
            return (q+(cmd,))[-n:]
        if cmd==2:return q[1:] if pop==0 else q[:-1]
        if turn==6:return (1-q[0],)+q[1:] if q else q
        v=(q[1:]+q[:1],q[-1:]+q[:-1],q[::-1])[turn%3]
        return tuple(1-x for x in v) if turn>=3 else v
    def status(q):
        return lights[2 if not q else 3 if len(q)==n else q[-end]]
    return _materialize((),op,status)


def task(kind,n,seed):
    from word_software import software
    from grow_other import other
    r=Random(seed+300)
    if kind=="queue":
        return software(seed,n),_queue(seed,n)
    if kind=="editor":
        return other(seed,n),job(n,0,1,5,1,*wiring(seed))
    if kind=="mixed":
        # Pair front removal with a transforming reorder, or back removal
        # with a plain cyclic shift. Neither pair occurs in source devices.
        p=r.randrange(2)
        turn=r.choice([3,4,5] if p==0 else [0,1])
    else:
        assert kind=="novel"
        p=r.randrange(2)
        turn=6
    machine=job(n,r.randrange(2),p,turn,r.randrange(2),*wiring(seed))
    return deploy_from_arrays(machine["graph"],machine["labels"]),machine


def informed():
    # Hand-given mechanics, all command bindings. No access to actual
    # installation parameters. Omit novel action. Same investigator.
    gs=[];ys=[];sizes=[]
    for n in range(2,6):
        for sp,po,tu,en in product(range(2),range(2),range(6),range(2)):
            obj=job(n,sp,po,tu,en,range(4),range(4))
            g=np.array(obj["graph"],np.int16)
            y=np.array(obj["labels"],np.int8)
            for p in permutations(range(4)):
                gs.append(g[:,p])
                ys.append(y)
                sizes.append(len(g))
    t=np.zeros((len(gs),max(sizes),4),np.int16)
    c=np.zeros(t.shape[:2],np.int8)
    for i,n in enumerate(sizes):
        t[i,:n]=gs[i]
        c[i,:n]=ys[i]
    return t,c,np.array(sizes),np.full(len(t),1./len(t))
