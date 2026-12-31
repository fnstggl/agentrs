"""Finite editor-state transitions. The graph construction is the object under audit."""
from math import comb,factorial
from fractions import Fraction
from collections import Counter
import numpy as np
from lab.aliases import build,pack,fit
from aliases import host
if __package__:
    from . import reference as r
else:
    import reference as r

check=r.check
FIXTURE=[[0,7,3],[6,2,9],[11,5,1],[8,10,4]]
TOKENS=r.BASIC+list(range(64,192))


def context(vm,rule):
    dep=vm.deps()
    gates=[j for j,d in enumerate(dep) if vm.types[j] is bool and d and d<={4,5}]
    gate=gates[-1] if rule else None
    stripped=vm.deps(gate)
    check(all(not d.intersection((4,5)) or d<={4,5,'token'} for d in stripped),'mixed dependencies')
    check(stripped[vm.out].isdisjoint((4,5)),'inspection depends on latches')
    for j,source in vm.writes.items():
        d=stripped[source]
        check(d<={'token',j} if j in (4,5) else not ({4,5}&d),'context split')
    # Every old half and every legal token. By the dependency check the halves separate.
    old,tok=np.meshgrid(np.arange(64),np.array(TOKENS))
    initial=np.tile(vm.initial,old.shape+(1,))
    initial[...,4]=initial[...,5]=old
    after,_,_=vm.tick(initial,tok)
    for j in (1,2):
        expected=np.where(tok//64==j,tok%64,old)
        check(np.array_equal(after[...,3+j],expected),'latch overwrite')
    if not rule:
        return [0]
    all_x=np.arange(4096)
    fed=np.tile(vm.initial,(len(all_x),1))
    fed[:,4]=all_x%64
    fed[:,5]=all_x//64
    _,_,q=vm.tick(fed,np.zeros_like(all_x),gate)
    expected=[r.predicate(rule,z) for z in range(4096)]
    check(np.array_equal(q,expected),'trigger truth table')
    check(sum(expected)==4096-(7**len(rule))*(4096//(8**len(rule))),'trigger mass')
    return [0,expected.index(True)]


def transitions(kind,rule,raw):
    vm=r.Machine(raw)
    dynamic=kind in r.KINDS[3:]
    cols=list(range(4))+([6,7,8,9] if dynamic else [])
    check(len(vm.initial)==len(cols)+2*int(dynamic),'state layout')
    check([vm.initial[j] for j in cols]==r.registers(kind,r.BLANK),'empty state')
    reps=context(vm,rule) if dynamic else [0]
    states=r.reachable(kind)
    actual=list(states)
    # The graph's dynamic operations must depend on the old context only via the gate.
    for ctx in reps:
        flag=r.predicate(rule,ctx)
        for start in range(0,len(states),128):
            sample=actual[start:start+128]
            prior=np.tile(vm.initial,(len(sample),len(TOKENS),1))
            data=np.asarray([r.registers(kind,s) for s in sample],dtype=np.int64)
            prior[:,:,cols]=data[:,None,:]
            if dynamic:
                prior[:,:,4]=ctx%64
                prior[:,:,5]=ctx//64
            later,values,_=vm.tick(prior,np.tile(TOKENS,(len(sample),1)))
            wanted=np.array([[r.registers(kind,r.step(kind,s,t,flag)) for t in r.BASIC] for s in sample])
            cut=len(r.BASIC)
            check(np.array_equal(later[:,:cut,cols],wanted),'set/copy/inspect transition')
            check(np.all(later[:,cut:,cols]==data[:,None,:]),'context input changed physical state')
            check(np.array_equal(values[:,cut-4:cut],data[:,:4]),'terminal result')
    return dict(states=len(states),depth=sorted(Counter(states.values()).items()),
                probes=len(states)*len(TOKENS)*len(reps),resources=vm.cost,sha=r.sha(raw))


def witnesses():
    z=129
    check(r.predicate(FIXTURE,z) and not r.predicate(FIXTURE,z+8),'fixture trigger')
    cases=[
        ([[0,1,z],[1,1],[0]],(0,1,1)),
        ([[0,1,z+8],[1,1],[0]],(0,0,0)),
        ([[0,1,z],[0,1],[1]],(0,0,1)),
        ([[1,2,z],[0,1,z],[2,1],[0]],(0,0,1)),
        ([[0,1,z],[1,2,0],[1,1],[0]],(0,1,0)),
        ([[0,1,z],[1,0,z],[1,1],[0,0],[1]],(1,1,0)),
        ([[0,1,z],[1,1],[1,0],[0]],(0,0,0)),
        ([[1,2,z],[0,1,z],[1,3,0],[2,1],[0]],(0,0,1)),
        ([[0,1,z],[0,2,0],[1,1],[0]],(0,0,0)),
        ([[0,1,z],[0,1],[1,0],[0]],(1,1,0)),
        ([[0,1,z],[2,1],[1,2,z],[0]],(0,0,0)),
    ]
    words=[line for line,_ in cases]
    for i,k in enumerate(('Keep','Subscribe','Share')):
        spec=(k,FIXTURE,0)
        expected=[a[i] for line,a in cases]
        check([r.inspect(spec,line)[1] for line in words]==expected,'invented answers')
        check([host.effects(spec,line) for line in words]==[r.inspect(spec,line) for line in words],'object path')
        raw=build(k,FIXTURE if i else []).dump().encode()
        check(r.Machine(raw).run(words)==expected,'editor graph')
    check(r.price(words)==host.charges(words),'cost')
    return dict(cases=len(cases),prices=r.price(words),words=r.sha(words))


def converse(n,candidates):
    # A fixed assignment and a flip vector determine one transcript, also under feedback.
    room=2**n
    weight=0
    for i in range(n+1):
        count=min(room,candidates*comb(n,i))
        weight+=count*15**(n-i)
        room-=count
    return float(Fraction(weight,candidates*16**n))


def run():
    graphs={}
    for kind in r.KINDS:
        rule=FIXTURE if kind in r.KINDS[3:] else []
        graphs[kind]=transitions(kind,rule,build(kind,rule).dump().encode())
    # Framing checks use every ordered operand pair and every context.
    for i,j in r.LABELS:
        for z in range(4096):
            word=[[i,j,z],[j,1],[i]]
            check(pack(word)==r.encode(word),'packed address')
    for i in range(33):
        for errors in range(i+1):
            y=[1]*errors+[0]*(i-errors)
            check(fit([0]*i,y)==r.reversal([0]*i,y),'display readout')
    count=factorial(12)//(factorial(4)*16)
    return dict(graphs=graphs,examples=witnesses(),copies=12*4096,functions=count,
                identification={str(i):converse(i-2,count) for i in (16,32)})


if __name__=='__main__':
    print(r.canonical(run()).decode())
