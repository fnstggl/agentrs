"""Exhaustive semantics, separate from fitting and selection."""
from lab.graph import Program
from lab.interlock import compile_vm as prior, all_programs
from .infer import Generator
from .factor import symbol
from hashlib import sha256
import json,sys,time

def signature(raw):
    p=Program.load(raw)
    assert p.dump()==raw and len(p.ops)<=32 and len(p.initial)<=1
    masks=[]
    for state in [0,1]:
        nxt=out=0
        for x in range(64):
            s,r=p.step((state,) if p.initial else (),x)
            assert r in (0,1) and (not s or s[0] in (0,1))
            nxt|=(s[0] if s else 0)<<x
            out|=r<<x
        masks.extend([nxt,out])
    return tuple(masks)

def certificate(memory):
    gen=Generator(memory)
    learned={}
    for j,(code,binding) in enumerate(gen.items):
        m=signature(gen.raw(j))
        if code is not None:assert m==symbol(code,binding)
        assert m not in learned
        learned[m]=j
    fixed={signature(prior(t)):i for i,t in enumerate(all_programs())}
    assert len(fixed)==len(all_programs())
    def summary(d):
        return [len(d),sha256(json.dumps(sorted(d)).encode()).hexdigest()]
    return dict(learned=summary(learned),supplied=summary(fixed),extra=len(learned.keys()-fixed.keys()),
                missing=len(fixed.keys()-learned.keys()),equivalent=learned.keys()==fixed.keys())
