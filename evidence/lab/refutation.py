"""Infer an executable relation from paid scalar observations on words."""
from dataclasses import dataclass
from .continuations import Circuit
from .polarity import Limit
from .graph import check


@dataclass(frozen=True)
class Fit:
    graph:Circuit
    tests:tuple
    anchors:tuple
    values:tuple

    def predict(self,w,i):
        """Unroll the one dependency of the emission, last letter first."""
        row=self.graph.emission
        sign=0
        for x in reversed(w):
            k=row[x]
            if k<0:
                tag=-k-1
                break
            sign^=k&1
            row=self.graph.update[k//2]
        else:
            tag=self.graph.initial[k//2]
        return self.values[tag//2][i]^(tag&1)^sign


def synthesize(a,m,buy,contexts,previous,bill):
    """Keep every previously distinguished register. Rebuild all connections."""
    check(1<=a<=64 and 1<=m<=256)
    tests=[]
    literals={}
    anchors=[]
    values=[]
    codes={}
    initial=[]

    def register(q):
        bill['signatures']+=1
        col=bytes(buy(i,q) for i in range(m))
        if col not in literals:
            if len(anchors)>=16:
                raise Limit('slots',bill)
            tag=2*len(anchors)
            literals[col]=tag
            literals[bytes(x^1 for x in col)]=tag+1
            anchors.append(q)
            values.append(col)
        tag=literals[col]
        suffix=bytes(buy(i,h+q) for h,i in contexts)
        if all(bit==col[i] for bit,(_,i) in zip(suffix,contexts,strict=True)):
            return -1-tag
        sig=col+suffix
        if sig not in codes:
            if len(tests)>=32:
                raise Limit('registers',bill)
            k=2*len(tests)
            codes[sig]=k
            codes[bytes(v^1 for v in sig)]=k+1
            initial.append(tag)
            tests.append(q)
        return codes[sig]

    for j,old in enumerate(previous):
        check(register(old)==2*j)
    def rule(q):
        return tuple(register((x,)+q) for x in range(a))
    emit=rule(())
    updates=tuple(rule(q) for q in tests)  # newly appended tests enter the queue
    graph=Circuit(tuple(initial),emit,updates,len(values))
    bill['builds']+=1
    vm=graph.program()
    bill['nodes_emitted']+=len(vm.ops)
    return Fit(graph,tuple(tests),tuple(anchors),tuple(values))


def separate(model,w,i,y,buy,bill):
    """Find adjacent unequal consequences along a falsified prediction."""
    row=model.graph.emission
    sign=0
    # V(w[:r] + q) xor sign at successive depths. The final point is
    # known from the literal or initialization even if no further reads occur.
    path=[(len(w),(),0)]
    for r in reversed(range(len(w))):
        k=row[w[r]]
        if k<0:
            path.append(None)
            break
        sign^=k&1
        row=model.graph.update[k//2]
        path.append((r,model.tests[k//2],sign))
    lo=0
    hi=len(path)-1
    while hi-lo>1:
        mid=(hi+lo)//2
        r,q,b=path[mid]
        if buy(i,w[:r]+q)^b==y:
            lo=mid
        else:
            hi=mid
        bill['bisections']+=1
    r,q,b=path[lo]
    h=w[:r-1]
    check(h)
    return h,w[r-1:r]+q


def learn(a,m,purchase,probes,mode,bill,log):
    """Input tapes and the procedure are separate from scoring and execution."""
    fixed=mode in ('fixed8','fixed32','fixed96')
    check(fixed or mode in ('sparse','vector','prefix'))
    memo={}
    def buy(i,w):
        key=(w,i)
        bill['requests']+=1
        if key not in memo:
            bit=purchase(i,w)
            check(type(bit) is int and bit in (0,1))
            memo[key]=bit
        return memo[key]

    basis={}
    if fixed:
        for h in probes[:int(mode[5:])]:
            for j in range(m):
                basis[h,j]=None
    model=synthesize(a,m,buy,basis,(),bill)
    if fixed:
        return model
    offers=iter((w,i) for w in probes for i in range(m))
    while True:
        mismatch=None
        # Old measurements, including words requested by the synthesizer,
        # can invalidate a new rule before any additional probes are bought.
        for (w,i),y in memo.items():
            forecast=model.predict(w,i)
            bill['checks']+=1
            if forecast!=y:
                mismatch=w,i,y,forecast
                break
        if mismatch is None:
            for w,i in offers:
                forecast=model.predict(w,i)
                bill['probe_predictions']+=1
                y=buy(i,w)
                if forecast!=y:
                    mismatch=w,i,y,forecast
                    break
        if mismatch is None:
            return model
        w,i,y,forecast=mismatch
        before=len(model.tests)
        event=dict(w=w,i=i,actual=y,predicted=forecast,prior=before)
        log.append(event)
        if mode=='prefix':
            for r in range(1,len(w)):
                basis[w[:r],i]=None
        else:
            h,q=separate(model,w,i,y,buy,bill)
            check((h,i) not in basis)
            event.update(history=h,refuted=q)
            for j in (range(m) if mode=='vector' else [i]):
                basis[h,j]=None
        bill['discriminators']=len(basis)
        model=synthesize(a,m,buy,basis,model.tests,bill)
        event['after']=len(model.tests)
        check(event['after']>before)
