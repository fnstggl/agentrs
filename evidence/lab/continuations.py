"""Realize a finite response relation by maintaining future observable values."""
from collections import Counter
from dataclasses import dataclass
from lab.graph import check
from lab.polarity import Limit,normalize
from bookflow.compile import Emitter


@dataclass(frozen=True)
class Circuit:
    """Rules are ordered by event. Negative codes are literals -(1+tag).
    Other codes refer to a register (integer part of code/2) with a low sign bit.
    """
    initial:tuple
    emission:tuple
    update:tuple
    slots:int

    def __post_init__(self):
        n=len(self.initial)
        a=len(self.emission)
        check(0<=n<=32 and len(self.update)==n and 1<=a<=64)
        check(type(self.slots) is int and 1<=self.slots<=16)
        check(all(type(x) is int and 0<=x<2*self.slots for x in self.initial))
        for row in (self.emission,*self.update):
            check(len(row)==a and all(type(x) is int and -2*self.slots<=x<2*n for x in row))

    def step(self,state,x):
        check(len(state)==len(self.initial) and type(x) is int and 0<=x<len(self.emission))
        check(all(type(z) is int and 0<=z<2*self.slots for z in state))
        def get(row):
            k=row[x]
            return -1-k if k<0 else state[k//2]^(k&1)
        return tuple(map(get,self.update)),get(self.emission)

    def program(self):
        e=Emitter()
        event=e.node('input')
        reads=[e.read(e.cell(v)) for v in self.initial]
        inverse=[i^1 for i in range(self.slots*2)]
        def source(k):
            if k<0:
                return e.literal(-1-k)
            return e.gather(reads[k//2],inverse) if k&1 else reads[k//2]
        def select(row):
            if max(row)<0:
                return e.gather(event,[-1-v for v in row])
            # Most common outcome is the default on the declared alphabet.
            base=Counter(row).most_common(1)[0][0]
            result=source(base)
            for letter,value in enumerate(row):
                if value!=base:
                    condition=e.eq(event,e.literal(letter))
                    result=e.choose(condition,source(value),result)
            return result
        for i,row in enumerate(self.update):
            e.write(i,select(row))
        answer=select(self.emission)
        if len(e.nodes)>256:
            raise Limit('instructions',dict(nodes=len(e.nodes)))
        return e.finish(answer)

    def run(self,w):
        check(1<=len(w)<=4096 and all(type(x) is int and 0<=x<len(self.emission) for x in w))
        return self.program().run(w)[-1]


def closure(a,measure,stats,registers=32,slots=16):
    """measure(q, x, original) returns function, reset column, is_constant
    for x followed by q. original is the previously interned function for q.
    A function is a byte string of bits in a shared observable ordering.
    """
    check(type(a) is int and 1<=a<=64 and type(registers) is int and 0<=registers<=32)
    check(type(slots) is int and 1<=slots<=16)
    columns={}
    addresses={}
    initial=[]
    tests=[]
    rules=[[-1]*a]
    layer=[((),None,0)]
    while layer:
        after=[]
        for x in range(a):
            for word,old,ix in layer:
                vec,c,literal=measure(word,x,old)
                stats['tests']+=1
                if c not in columns:
                    j=stats['slots']
                    stats['slots']+=1
                    if j>=slots:
                        raise Limit('slots',stats)
                    columns[c]=2*j
                    columns[bytes(v^1 for v in c)]=2*j+1
                if literal:
                    rule=-1-columns[c]
                    stats['literal']+=1
                elif vec in addresses:
                    rule=addresses[vec]
                    stats['repeated']+=1
                    stats['flipped']+=rule&1
                else:
                    j=len(initial)
                    stats['registers']=j+1
                    if j>=registers:
                        raise Limit('registers',stats)
                    initial.append(columns[c])
                    rule=2*j
                    addresses[vec]=rule
                    addresses[bytes(v^1 for v in vec)]=rule+1
                    w=(x,)+word
                    tests.append(w)
                    rules.append([-1]*a)
                    after.append((w,vec,j+1))
                rules[ix][x]=rule
        layer=after
    circuit=Circuit(tuple(initial),tuple(rules[0]),tuple(tuple(r) for r in rules[1:]),stats['slots'])
    vm=circuit.program()
    stats['nodes']=len(vm.ops)
    stats['bytes']=len(vm.dump().encode())
    return circuit,tests,dict(stats)


def exact(letters,alternatives,registers=32,slots=16,work_cap=1_000_000):
    """No traversal of the joint state space. One coordinate per component state."""
    a=letters
    check(type(a) is int and 1<=a<=64 and type(work_cap) is int and 1<=work_cap<=10**8)
    stats=Counter()
    def spend(c):
        if stats['work']+c>work_cap:
            raise Limit('work',stats)
        stats['work']+=c
    family=set()
    for t,y in alternatives:
        stats['received']+=1
        if stats['received']>4096:
            raise Limit('sources',stats)
        spend(len(t))
        family.add(normalize(a,t,y))
    check(bool(family))
    stats['distinct']=len(family)
    base=[]
    final=[[] for _ in range(a)]
    dest=[[] for _ in range(a)]
    for graph in sorted(family):
        start=len(final[0])
        base.append(start)
        for row in graph:
            for x,(bit,j) in enumerate(row):
                final[x].append(bit)
                dest[x].append(j+start)
    size=len(final[0])
    stats['coordinates']=size
    lengths=[right-left for left,right in zip(base,base[1:]+[size],strict=True)]
    def look(q,x,old):
        spend(size)
        col=bytes(final[x]) if old is None else bytes(old[j] for j in dest[x])
        origin=bytes(col[k] for k in base)
        literal=all(col[k:k+m].count(col[k])==m for k,m in zip(base,lengths,strict=True))
        return col,origin,literal
    return closure(a,look,stats,registers,slots)
