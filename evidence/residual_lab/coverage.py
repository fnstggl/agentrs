"""Verify entire anonymous responses on development tasks, including the
absence of every held-out target update under any practice-only binding."""
import json
import numpy as np
from .practice import load
from .infer import Generator
from interlock.host import Device
from lab.graph import Program
from .certificate import signature
from lab.interlock import compile_vm

def verify():
    count=0
    for h in range(20,28):
        g=Generator(load(h))
        idx=np.arange(len(g.items))
        # A necessary condition for exact recovery is agreement on these
        # words. Check all remaining candidates on both states, all frames.
        screen=np.random.default_rng(h*700).integers(0,64,(128,8)).tolist()
        raw=g.simulate(idx,screen)
        for kind in ['latch','reset']:
            for side in (0,1):
                host=Device(h,kind,side)
                target=signature(compile_vm(host.reference()))
                good=idx[np.all(raw==np.array(list(map(host.answer,screen))),axis=1)]
                exact=[i for i in good if signature(g.raw(i))==target]
                assert len(exact)==1 and not g.practiced[exact[0]]
                count+=1
    return dict(covered=count,whole=0)
if __name__=='__main__':print(json.dumps(verify()))
