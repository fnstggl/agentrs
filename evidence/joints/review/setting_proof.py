"""Exhaustive local transition proof and terminal disjunction check."""
from functools import lru_cache
import numpy as np
if __package__:
    from . import integer_read as vm,setting as s
else:
    import integer_read as vm,setting as s
require=s.require
SYMBOLS=[t for t in range(88) if t<8 or ((t-8)//4)%4!=t%4]+[88]
VERIFIED=set()


def inspect(program):
    # An expression may combine any number of slots only when it belongs
    # to the token-independent readout circuit. Every other intermediate
    # must be a function of at most one old slot and the current token.
    deps=[]
    code=[]
    parents=[]
    for op,args in program.instructions:
        ref=[]
        sources=0
        label=[op]
        for k,a in zip(vm.ARGS[op],args):
            if k in ('v','b'):
                ref.append(a)
                sources|=deps[a]
                label.append(code[a])
            else:
                label.append(tuple(a.tolist()) if k=='t' else a)
        if op=='input':
            sources|=65536
        if op=='read':
            sources|=1<<args[0]
        parents.append(ref)
        code.append(tuple(label))
        deps.append(sources)
    require(not deps[program.output]&65536,'terminal input path')
    ancestry={program.output}
    for i in reversed(range(len(code))):
        if i in ancestry:
            ancestry.update(parents[i])
    require(all(i in ancestry or (mask&65535).bit_count()<=1
                for i,mask in enumerate(deps)),'mixed intermediate')
    for i,ref in program.writes.items():
        require(deps[ref]&65535==1<<i,'nonlocal update')
    # This tuple expands every reference and includes all literals.
    return code[program.output]


def terminal(program,fingerprint):
    if fingerprint in VERIFIED:
        return
    rows=np.arange(65536,dtype=np.int64)
    state=[(rows>>j)&1 for j in range(16)]
    _,z=program.step(np.full(65536,88,dtype=np.int64),state)
    require(np.array_equal(z,(rows>0).astype(int)),'terminal disjunction')
    VERIFIED.add(fingerprint)


@lru_cache(4096)
def prove(raw,shift,masks,edit='intact'):
    require(edit in ('intact','sham','cut'),'treatment')
    program=vm.Interpreter(raw)
    require(program.initial.tolist()==[1]*16 and set(program.writes)==set(range(16)),'setting cells')
    fingerprint=inspect(program)
    terminal(program,fingerprint)
    if edit=='cut':
        # The forbidden second address path now tests (x,x) for every y.
        masks=tuple(3*(p&1)+12*((p>>3)&1) for p in masks)
    table=s.table(shift,masks)+[s.UNIVERSE]
    x=np.array(SYMBOLS,np.int64)
    expected=np.array([table[i] for i in SYMBOLS],np.int64)
    for old in (0,1):
        state=[old]*16
        new,y=program.step(x,state)
        require(all(int(v)==old for v in state) and np.all(y==old),'pre-step readout')
        for cell,seen in enumerate(new):
            # The independent host numbers mount zero as most significant.
            position=int(f'{cell:04b}'[::-1],2)
            require(np.array_equal(seen,(expected>>position)&old),'single assignment')
    return s.sha(fingerprint)
