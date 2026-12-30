"""Practice simulator. No target assignments, formulas or graph identities on the interface."""
from random import Random
from collections import Counter
import numpy as np
from lab.interlock import all_programs,simulate
from .infer import identify, Exhausted, Memory

def lesson(h,verify=False):
    g=all_programs()
    bank=np.flatnonzero((g[:,4]>=0)&(g[:,3]==0)&~((g[:,4]==0)&(g[:,5]==0))&~((g[:,4]==1)&(g[:,5]==1)))
    rng=Random(217002+h)
    sampler=np.random.default_rng(h+70771)
    memory=Memory()
    archive=[]
    for j in range(48):
        selected=int(rng.choice(bank))
        hidden=g[[selected]]
        # Advance the same public practice tape as interlock/train.py.
        for _ in range(56):rng.choice([0,63])
        def paid(word):
            return int(simulate(hidden,[word])[0,0])
        cache={}
        try:
            source=identify(paid,sampler,cache)
            found=memory.learn(source)
            if verify:
                from .factor import Program,compile_vm
                for t,b in found:
                    program=Program.load(compile_vm(t,b))
                    for w,y in cache.items():assert program.run(w)[-1]==y
        except Exhausted:
            found=[]
        archive.append(dict(episode=j,paid=len(cache),learned=found,
                            data=[(word,label) for word,label in cache.items()]))
    return memory,archive
