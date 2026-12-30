"""Finite-query forward identification by discrimination trees.

Only the alphabet, a callable measurement port and probe words enter fit.
Successful returns agree with paid measurements. There is no equivalence oracle.
"""
from itertools import product
from lab.graph import check
from lab.polarity import Limit,compile_relation


class _Measurements:
    """A private query cache, local to a single compilation."""
    def __init__(self,a,ask):
        check(type(a) is int and 1<=a<=64)
        self.a=a
        self.ask=ask
        self.paid={}
        self.width=0
        self.events=0

    def column(self,w):
        if w not in self.paid:
            if len(w)>4096:
                raise Limit("length",dict(length=len(w)))
            n=len(self.paid)+1
            if n*max(1,self.width)>2**18 or self.events+len(w)>2**23:
                raise Limit("internal",dict(measurements=n-1))
            check(type(w) is tuple and w and all(type(x) is int and 0<=x<self.a for x in w))
            y=self.ask(w)
            check(type(y) is bytes and 1<=len(y)<=4096 and max(y)<=1)
            if not self.width:
                self.width=len(y)
            check(len(y)==self.width)
            self.paid[w]=y
            self.events+=len(w)
        return self.paid[w]


class _Tree:
    """Each new leaf is separated from its old leaf by one suffix."""
    def __init__(self,port,j):
        self.port=port
        self.j=j
        self.access=[()]
        self.root=0

    def observe(self,w):
        return self.port.column(w)[self.j]

    def sift(self,w):
        node=self.root
        while type(node) is list:
            node=node[1+self.observe(w+node[0])]
        return node

    def build(self):
        self.edges=[]
        for u in self.access:
            for x in range(self.port.a):
                w=u+(x,)
                self.edges.append((self.observe(w),self.sift(w)))

    def discrepancy(self,words):
        a=self.port.a
        for w in words:
            z=0
            for x in w:
                bit,z=self.edges[a*z+x]
            if bit!=self.port.paid[w][self.j]:
                return w
        return None

    def split(self,w):
        # The response to access(state_at_i) + w[i:] starts at truth
        # and ends at the model's final emission. Binary search needs
        # unequal endpoints, not monotonicity.
        states=[0]
        for x in w:
            states.append(self.edges[self.port.a*states[-1]+x][1])
        i,k=0,len(w)-1
        check(k>0)
        left=self.observe(w)
        while k-i>1:
            m=(i+k)//2
            if self.observe(self.access[states[m]]+w[m:])==left:
                i=m
            else:
                k=m
        access=self.access[states[i]]+(w[i],)
        leaf=states[k]
        suffix=w[k:]
        check(self.observe(access+suffix)==left and self.observe(self.access[leaf]+suffix)!=left)
        if len(self.access)==64:
            raise Limit("component",dict(states=65))
        subtree=[suffix,leaf,leaf]
        subtree[1+left]=len(self.access)
        self.access.append(access)
        node=self.root
        if type(node) is int:
            check(node==leaf)
            self.root=subtree
            return
        while True:
            side=1+self.observe(access+node[0])
            if type(node[side]) is int:
                check(node[side]==leaf)
                node[side]=subtree
                break
            node=node[side]

    def export(self):
        # Lift transition emissions to state outputs. The empty history
        # is unobserved. Reuse an incoming reset copy if one exists.
        root=next((p for p in self.edges if p[1]==0),(0,0))
        copies=[root]
        names={root:0}
        table=[]
        for _,z in copies:
            for x in range(self.port.a):
                p=self.edges[self.port.a*z+x]
                if p not in names:
                    names[p]=len(copies)
                    copies.append(p)
                table.append(names[p])
        if len(copies)>64:
            raise Limit("component",dict(states=len(copies)))
        return table,[p[0] for p in copies]


def _challenge(port):
    a=port.a
    depth=min(16,512//(a**3))
    if depth==0:
        return
    ask=port.column
    controls=[(x,y) for x,y in product(range(a),repeat=2)]
    base={tail:ask(tail) for tail in controls}
    pending=set(range(port.width))
    witnesses=set()
    for k in range(1,depth+1):
        found=set()
        for x in range(a):
            left=pending.copy()
            for tail in controls:
                if tail[0]==x:
                    continue
                shifted=ask((x,)*k+tail)
                for j in tuple(left):
                    if shifted[j]!=base[tail][j]:
                        where=k if shifted[j]!=ask(tail[-1:])[j] else 0
                        witnesses.add((where,x,tail))
                        left.remove(j)
                        found.add(j)
        pending-=found
        if not pending:
            break
    for k,x,tail in sorted(witnesses):
        access=(x,)*k+tail[:1]
        for r in range(1,2*depth+1):
            ask((x,)*r+tail)
            if r<=depth:
                q=access+(x,)*r
                ask(q+tail[-1:])
                ask(q+tail)


def fit_model(a,ask,probes):
    """Infer each terminal separately, sharing all purchased vectors."""
    port=_Measurements(a,ask)
    for x in range(a):
        port.column((x,))
    for i,w in enumerate(probes):
        if i==65536:
            raise Limit("probes",dict(count=i+1))
        check(type(w) is tuple and 1<=len(w)<=4096 and all(type(x) is int and 0<=x<a for x in w))
        port.column(w)
    _challenge(port)
    machines=[_Tree(port,j) for j in range(port.width)]
    while True:
        for model in machines:
            model.build()
        ordered=sorted(port.paid,key=lambda w:(len(w),w))
        issues=[m.discrepancy(ordered) for m in machines]
        if not any(issues):
            # Conformance check one transition past the access cover.
            # It is intentionally finite and can miss deeper aliases.
            prefixes={u for m in machines for u in m.access}
            for u in sorted(prefixes,key=lambda w:(len(w),w)):
                for x,y in product(range(a),repeat=2):
                    port.column(u+(x,y))
            if len(port.paid)==len(ordered):
                return [m.export() for m in machines]
            continue
        # Freeze discrepancies for this round before making more queries.
        for model,w in zip(machines,issues,strict=True):
            if w is not None:
                model.split(w)


def fit_scalar_model(a,m,buy,probes):
    """Same procedure with a separate paid scalar port for each terminal."""
    check(type(m) is int and 1<=m<=4096)
    samples=[]
    for k,w in enumerate(probes):
        if k==65536:
            raise Limit("probes",dict(count=k+1))
        samples.append(w)
    options=[]
    for j in range(m):
        def single(w):
            y=buy(j,w)
            check(type(y) is int and y in (0,1))
            return bytes([y])
        options.extend(fit_model(a,single,samples))
    return options


def fit(a,ask,probes):
    return compile_relation(a,fit_model(a,ask,probes),state_cap=256,slot_cap=16)[0]


def fit_scalar(a,m,buy,probes):
    return compile_relation(a,fit_scalar_model(a,m,buy,probes),state_cap=256,slot_cap=16)[0]
