"""Exact sets of assignments to unknown finite operations under recurring calls."""
from .graph import check


class Exhausted(Exception):
    pass


class Assignments:
    """Reduced ordered diagrams. Terminals are false and true.

    Variable i names an unknown return. A skipped level allows every return.
    Equality guards, not fresh choices of a branch, implement repeated calls.
    """
    def __init__(self,n,radix,order=None,limit=2_000_000,capacity=250_000):
        check(type(n) is int and type(radix) is int and 1<=n<=256 and 2<=radix<=16)
        check(type(limit) is int and type(capacity) is int and limit>0 and 2<=capacity<=500_000)
        self.n=n
        self.r=radix
        self.order=tuple(range(n) if order is None else order)
        check(all(type(i) is int for i in self.order) and sorted(self.order)==list(range(n)))
        self.rank=[self.order.index(i) for i in range(n)]
        self.level=[n,n]
        self.sons=[(),()]
        self.tally=[0,1]
        self.powers=[radix**i for i in range(n+1)]
        self.index={}
        self.joins={}
        self.guards={}
        self.work=0
        self.limit=limit
        self.capacity=capacity
        self.stopped=None

    def spend(self):
        if self.stopped:
            raise Exhausted(self.stopped)
        if self.work>=self.limit:
            self.stopped='work'
            raise Exhausted(self.stopped)
        self.work+=1

    def meter(self):
        return dict(work=self.work,limit=self.limit,nodes=len(self.level),capacity=self.capacity,
                    unions=len(self.joins),guards=len(self.guards),stopped=self.stopped)

    def ways(self,root,depth=0):
        return self.tally[root]*self.powers[self.level[root]-depth]

    def make(self,level,children):
        self.spend()
        if children.count(children[0])==self.r:
            return children[0]
        key=(level,children)
        if key in self.index:
            return self.index[key]
        if len(self.level)>=self.capacity:
            self.stopped='nodes'
            raise Exhausted(self.stopped)
        check(len(children)==self.r and all(self.level[k]>level for k in children))
        code=len(self.level)
        self.index[key]=code
        self.level.append(level)
        self.sons.append(children)
        self.tally.append(sum(self.ways(k,level+1) for k in children))
        return code

    def either(self,a,b):
        self.spend()
        if a==b or not b or a==1:
            return a
        if not a or b==1:
            return b
        if b<a:
            a,b=b,a
        key=(a,b)
        if key not in self.joins:
            top=min(self.level[a],self.level[b])
            x=self.sons[a] if self.level[a]==top else (a,)*self.r
            y=self.sons[b] if self.level[b]==top else (b,)*self.r
            children=tuple(self.either(i,j) for i,j in zip(x,y,strict=True))
            self.joins[key]=self.make(top,children)
        return self.joins[key]

    def separate(self,root,index):
        """Return a tuple of assignment sets, one per value of variable index."""
        self.spend()
        if not root:
            return (0,)*self.r
        where=self.rank[index]
        top=self.level[root]
        key=(root,index)
        if key in self.guards:
            return self.guards[key]
        if top<where:
            cells=[self.separate(child,index) for child in self.sons[root]]
            parts=tuple(self.make(top,c) for c in zip(*cells,strict=True))
        else:
            row=self.sons[root] if top==where else (root,)*self.r
            parts=tuple(self.make(where,(0,)*v+(child,)+(0,)*(self.r-1-v))
                        if child else 0 for v,child in enumerate(row))
        self.guards[key]=parts
        return parts

    def pick(self,root,rank=0):
        check(type(rank) is int and 0<=rank<self.ways(root))
        out=[0]*self.n
        for level,index in enumerate(self.order):
            self.spend()
            row=self.sons[root] if self.level[root]==level else (root,)*self.r
            for v,node in enumerate(row):
                size=self.ways(node,level+1)
                if rank<size:
                    root=node
                    out[index]=v
                    break
                rank-=size
        check(root==1 and rank==0)
        return out

    def includes(self,root,table):
        check(len(table)==self.n and all(type(i) is int and 0<=i<self.r for i in table))
        while root>1:
            self.spend()
            root=self.sons[root][table[self.order[self.level[root]]]]
        return bool(root)
