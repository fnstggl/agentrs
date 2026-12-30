"""Learn a one-bit transducer from reset experiments. No task generator import.
Assumes six binary channels, quiescent zero, an informative terminal zero,
and two observable states reachable after six frames. No state labels.
"""
from itertools import combinations, product, permutations
from collections import Counter
from hashlib import sha256
import numpy as np
from lab.graph import Program,check

ZERO=(0,)*6
def bit(w,i):
    return w >> i & 1

def experiment(ask,rng):
    """All reset experiments last eight frames. The first discovered state's
    name is its observable response relative to rest on a final zero."""
    cache={}
    def pay(word):
        check(len(word)==8)
        if word not in cache:
            y=ask(word)
            check(y in (0,1))
            cache[word]=int(y)
        return cache[word]
    polarity=pay(ZERO+(0,0))
    def response(pre,x):
        return pay(pre+(x,0))^polarity
    # First identify an input that writes the other state from rest.
    row0=[response(ZERO,i) for i in range(64)]
    check(1 in row0)
    alt=ZERO[1:]+(row0.index(1),)
    row1=[response(alt,i) for i in range(64)]
    check(row0!=row1)
    read=[[pay(ZERO+(v,x))^polarity for x in range(64)] for v in (0,row0.index(1))]
    check(read[0][0]==0 and read[1][0]==1)
    model=np.array([row0,row1],dtype=int),np.array(read,dtype=int)
    # Independent random words diagnose failures of the assumed memory size.
    for _ in range(32):
        word=tuple(map(int,rng.integers(0,64,8)))
        s=0
        for x in word[:-1]:
            s=model[0][s,x]
        check(model[1][s,word[-1]]==pay(word)^polarity)
    return model,cache

def support(A):
    return tuple(j for j in range(6) if np.any(A!=A[:,np.arange(64)^(1<<j)]))

def mask(bits):
    return sum(int(v)<<j for j,v in enumerate(bits))

def decompose(T,O):
    """Discover a pair of inputs admitting a single interface bit.
    Two settings share the bit iff every possible continuation agrees.
    Learn both truth functions and the terminal readout from measurements.
    """
    active=support(T)
    terminal=support(O)
    if len(active)!=3 or len(terminal)!=1 or terminal[0] in active:return []
    d=terminal[0]
    out=mask(O[s,x<<d] for x in range(2) for s in range(2))
    results=[]
    for a,b in combinations(active,2):
        c=next(i for i in active if i not in (a,b))
        residual=[]
        for j in range(4):
            w=((j&1)<<a)|((j>>1)<<b)
            residual.append(tuple(int(T[s,w|(x<<c)]) for x in range(2) for s in range(2)))
        labels=list(dict.fromkeys(residual))
        if len(labels)!=2:continue
        inner=mask(labels.index(r) for r in residual)
        outer=mask(labels[z][2*x+s] for x in range(2) for z in range(2) for s in range(2))
        # Canonicalize which of the two channels comes first.
        flip=mask(bit(inner,idx) for idx in (0,2,1,3))
        if flip<inner:inner,a,b=flip,b,a
        results.append(((inner,outer,out),(a,b,c,d)))
    return results

def symbol(code,binding):
    """Extensional signature for deduplication only. Never deployed."""
    g,h,o=code
    a,b,c,d=binding
    def value(s,x):
        z=bit(g,bit(x,a)+2*bit(x,b))
        return bit(h,s+2*z+4*bit(x,c)),bit(o,s+2*bit(x,d))
    return tuple(mask(value(s,x)[j] for x in range(64)) for s in range(2) for j in range(2))

def compile_vm(code,binding,cut=False,sham=False):
    """Lower anonymous learned functions via reduced binary decision graphs."""
    g,h,o=code
    a,b,c,d=binding
    nodes=[['input'],['constant',0],['constant',1],['read',0]]
    def add(*parts):
        nodes.append(list(parts))
        return len(nodes)-1
    def pin(i):
        return add('gather',0,[bit(x,i) for x in range(64)])
    def branch(f,indices):
        # Shannon expansion, pruning tests that cannot affect the result.
        if len(set(f))==1:return 1+f[0]
        mid=len(f)//2
        if f[:mid]==f[mid:]:return branch(f[:mid],indices[:-1])
        lo=branch(f[:mid],indices[:-1])
        hi=branch(f[mid:],indices[:-1])
        return add('select',add('compare',indices[-1],2),hi,lo)
    def table(t,*idx):
        return branch(tuple(bit(t,j) for j in range(1<<len(idx))),idx)
    z=table(g,pin(a),pin(b))
    # Exactly one intervened connection. Keep placeholder ops in every arm.
    copy=add('affine',z,1,0)
    interface=add('affine',1 if cut else copy if sham else z,1,0)
    nxt=table(h,3,interface,pin(c))
    out=table(o,3,pin(d))
    add('write',0,nxt)
    if len(nodes)>32:
        # Preserve every existing export within budget. If the generic
        # truth-function tree overflows, share pure tests and subtrees.
        # Keep the intervention and duplicate affine nodes distinct.
        mapped,shared,compact={},{},[]
        for j,node in enumerate(nodes):
            op,*args=node
            if op in ('compare','select'):
                args=[mapped[v] for v in args]
                key=tuple([op,*args])
                if key in shared:
                    mapped[j]=shared[key]
                    continue
                shared[key]=len(compact)
            elif op in ('affine','gather'):args[0]=mapped[args[0]]
            elif op=='write':args[1]=mapped[args[1]]
            mapped[j]=len(compact)
            compact.append([op,*args])
        nodes,out=compact,mapped[out]
    check(len(nodes)<=32)
    return Program(dict(nodes=nodes,out=out,initial=[0])).dump()

class Memory:
    def __init__(self):
        self.counts=Counter()
    def learn(self,model):
        fact=decompose(*model)
        for code,bind in fact:
            T,O=model
            check(symbol(code,bind)==tuple(mask(A[s]) for s in (0,1) for A in (T,O)))
            self.counts[code]+=1/len(fact)
        return fact
    def generate(self,recombine=True):
        freq=[Counter() for _ in range(3)]
        for code,n in self.counts.items():
            for j,f in enumerate(code):freq[j][f]+=n
        for code in (product(*freq) if recombine else iter(self.counts)):
            for bind in permutations(range(6),4):
                if bit(code[0],1)==bit(code[0],2) and bind[0]>bind[1]:continue
                yield code,bind,float(np.prod([freq[j][v] for j,v in enumerate(code)]))
