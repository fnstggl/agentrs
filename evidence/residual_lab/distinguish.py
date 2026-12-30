"""Finite experiments for a missing internal distinction.

The only feedback is a final binary observation after a nonempty reset word.
The state coordinates are named by future experiments. A different number of
coordinates and a different transition graph may be needed on each task.
No host state bound, graph, equivalence oracle or answer table is required.
"""
from itertools import combinations,product
from .factor import Program,check
from hashlib import sha256

def digest(raw):
    return sha256(raw.encode()).hexdigest()

class OutOfReceipts(Exception):pass

def sufficient(codes):
    """Smallest separating subset for this observed partition, bounded exact
    search followed by deletion for wide bases. Never merge two known states."""
    n=len(codes[0])
    def ok(cols):
        return len({tuple(c[j] for j in cols) for c in codes})==len(codes)
    if n<=12:
        for k in range(n+1):
            for cols in combinations(range(n),k):
                if ok(cols):return cols
    cols=list(range(n))
    for j in reversed(range(n)):
        q=[i for i in cols if i!=j]
        if ok(q):cols=q
    check(ok(cols))
    return tuple(cols)

def circuit(codes,edges,outputs,mode='live',axis=0):
    """Compile a terminal predictor and next-bit functions as shared decisions.
    No word or state lookup. The meaning of bit i is the answer to a suffix.
    """
    selected=sufficient(codes)
    d=len(selected)
    check(mode in ('live','cut','sham') and (not d or 0<=axis<d))
    bits=[tuple(row[i] for i in selected) for row in codes]
    nodes=[['input'],['constant',0],['constant',1]]
    cache={}
    def add(*op):
        if op not in cache:
            cache[op]=len(nodes)
            nodes.append(list(op))
        return cache[op]
    reads=[add('read',i) for i in range(d)]
    def decision(samples):
        values={v for x,v in samples}
        if len(values)==1:return 1+next(iter(values))
        coordinate=next(i for i in range(d+1) if len({x[i] for x,v in samples})>1)
        val=min(x[coordinate] for x,v in samples)
        left=decision([(x,v) for x,v in samples if x[coordinate]==val])
        right=decision([(x,v) for x,v in samples if x[coordinate]!=val])
        if left==right:return left
        test=add('compare',(reads+[0])[coordinate],add('constant',val))
        return add('select',test,left,right)
    domain=[(s,a) for s,row in enumerate(edges) for a in range(len(row))]
    out=decision([(bits[s]+(a,),outputs[s][a]) for s,a in domain])
    for i in range(d):
        update=decision([(bits[s]+(a,),bits[edges[s][a]][i]) for s,a in domain])
        copy=add('affine',update,1,0)
        if i==axis:
            if mode=='cut':update=bits[0][i]+1
            if mode=='sham':update=copy
        add('write',i,update)
    return Program(dict(initial=list(bits[0]),nodes=nodes,out=out)).dump(),selected

class Learner:
    def __init__(self,alphabet,ceiling,ask,paid=()):
        self.A=range(alphabet)
        self.ceiling=ceiling
        self.ask=ask
        self.data={}
        self.prefix=[()]
        self.tests=[]
        self.attempts=[]
        self.changes=[]
        self.graph=None
        self.edges=None
        for w,y in paid:
            w=tuple(w)
            check(w and all(a in self.A for a in w) and w not in self.data and y in (0,1))
            self.data[w]=y
        check(len(self.data)<=ceiling)
    def measure(self,w,why):
        w=tuple(w)
        if w in self.data:return self.data[w]
        if len(self.data)>=self.ceiling:raise OutOfReceipts()
        prediction=self.predict(w) if self.graph else None
        # The complement is a possible bit, not credited as a competing graph.
        event=(w,why,prediction,digest(self.graph) if self.graph else None)
        self.attempts.append(event)
        y=self.ask(event)
        check(type(y) is int and y in (0,1))
        self.data[w]=y
        return y
    def predict(self,w):
        return Program.load(self.graph).run(list(w))[-1]
    def signature(self,p):
        return tuple(self.measure(p+s,'interface') for s in self.tests)
    def close(self):
        # Transactional rebuild. A partial measurement cannot alter the last VM.
        states=self.prefix.copy()
        codes=[self.signature(p) for p in states]
        index={c:i for i,c in enumerate(codes)}
        check(len(index)==len(codes))
        edges=[];outputs=[]
        for p in states:
            edge=[];row=[]
            for a in self.A:
                u=p+(a,)
                row.append(self.measure(u,'output'))
                v=self.signature(u)
                if v not in index:
                    index[v]=len(states)
                    states.append(u);codes.append(v)
                edge.append(index[v])
            edges.append(edge);outputs.append(row)
        raw,cols=circuit(codes,edges,outputs)
        self.prefix=states
        self.codes,self.edges,self.outputs=codes,edges,outputs
        self.graph=raw
        self.axes=[self.tests[i] for i in cols]
    def refine(self,w):
        # Decompose the wrong word into prefixes represented by the graph.
        # At cut 0 the response is the observed one. At the last cut it must
        # equal the graph's one-symbol response. A differing adjacent pair
        # certifies which transition merged distinguishable histories.
        path=[0]
        for a in w[:-1]:path.append(self.edges[path[-1]][a])
        def q(i):return self.measure(self.prefix[path[i]]+w[i:],'localize')
        lo,hi=0,len(w)-1
        check(q(lo)!=q(hi))
        while hi-lo>1:
            mid=(lo+hi)//2
            if q(mid)==q(lo):lo=mid
            else:hi=mid
        new=self.prefix[path[lo]]+(w[lo],)
        old=self.prefix[path[hi]]
        suffix=w[hi:]
        check(new!=old and suffix not in self.tests and self.signature(new)==self.signature(old))
        self.changes.append((new,old,suffix,q(lo),q(hi),digest(self.graph)))
        self.tests.append(suffix)
    def run(self,experiments):
        chosen=iter(experiments)
        try:
            self.close()
            while True:
                witness=next((w for w,y in self.data.items() if self.predict(w)!=y),None)
                if witness:
                    self.refine(witness)
                    self.close()
                    continue
                w=next((tuple(w) for w in chosen if tuple(w) not in self.data),None)
                if w is None:return 'schedule exhausted'
                self.measure(w,'challenge')
        except OutOfReceipts:return 'budget'
    def valid(self):
        return self.graph is not None and all(self.predict(w)==y for w,y in self.data.items())

def short_first(alphabet=2):
    for n in range(1,33):
        yield from product(range(alphabet),repeat=n)
