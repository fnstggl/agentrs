"""Exact finite-bank cell scores on uniformly randomized worksheets.

The scope is always the bank supplied by the caller. No inference about
omitted compatible programs is performed. No generator or solver imports.
"""
from collections import Counter
from functools import lru_cache
from math import comb


class Budget(Exception):
    pass


def require(ok):
    if not ok:
        raise ValueError("invalid worksheet bank or option")


def normalize(row):
    if len(row)==3:
        row = (*row,0)
    law,pairs,leaf,flip = row
    require(law in ("simple","current","history") and type(flip) is int and flip in (0,1))
    p = tuple(tuple(z) for z in pairs)
    output = tuple(leaf)
    require(all(type(i) is int and 0<=i<8 for i in output))
    if law=="simple":
        require(not p and len(leaf)==1)
    else:
        require(len(p)==len(set(p))==7 and len(output)==8 and len(set(output))==8)
        require(all(len(pair)==2 and pair[0]!=pair[1] and
                    all(type(i) is int and 0<=i<8 for i in pair) for pair in p))
    return law,p,output,flip


def order(rows):
    # A common variable order is needed for canonical equality. Give
    # high-level comparison arguments priority, retaining all 16 variables.
    importance = [0]*16
    for law,pairs,leaf,flip in rows:
        for k,(a,b) in enumerate(pairs):
            size = 64 if k==0 else 16 if k<=2 else 4
            importance[a] += size
            importance[b+8*(law=="history")] += size
        for j in leaf:
            importance[j] += 1
    return tuple(sorted(range(16),key=lambda k:(-importance[k],k)))


class Diagram:
    def __init__(self,rows,limit):
        self.order = order(rows)
        self.level = [16]*4
        self.edges = [()]*4
        self.cache = {}
        self.memo = {}
        self.limit = limit
        self.stats = Counter()
        self.work = 0

    def bill(self,key,n=1):
        self.stats[key] += n
        self.work += n
        if self.work>self.limit:
            raise Budget

    def branch(self,level,children):
        if children.count(children[0])==4:
            return children[0]
        key = level,children
        if key not in self.cache:
            self.bill("nodes")
            self.cache[key] = len(self.edges)
            self.edges.append(children)
            self.level.append(level)
        return self.cache[key]

    def split(self,i,level,x):
        return self.edges[i][x] if self.level[i]==level else i

    def conditional(self,a,b,yes,no):
        if yes==no:
            return yes
        if a<4 and b<4:
            return yes if a<b else no
        key = a,b,yes,no
        if key not in self.memo:
            self.bill("conditionals")
            top = min(self.level[i] for i in key)
            kids = tuple(self.conditional(*(self.split(i,top,x) for i in key))
                         for x in range(4))
            self.memo[key] = self.branch(top,kids)
        return self.memo[key]

    def build(self,row):
        law,pairs,leaf,flip = row
        def column(i,reverse=False):
            return self.branch(self.order.index(i),(3,2,1,0) if reverse else (0,1,2,3))
        def visit(k):
            if k>=7:
                return column(leaf[k-7],flip)
            a,b = pairs[k]
            return self.conditional(column(a),column(b+8*(law=="history")),visit(2*k+1),visit(2*k+2))
        self.bill("graphs")
        return column(leaf[0],flip) if law=="simple" else visit(0)

    def different(self,left,right):
        if left==right:
            return None
        vector = [0]*16
        while max(left,right)>=4:
            k = min(self.level[left],self.level[right])
            for v in range(4):
                a,b = self.split(left,k,v),self.split(right,k,v)
                if a!=b:
                    vector[self.order[k]] = v
                    left,right = a,b
                    break
        # The first row sets each desired nonzero reference. A zero keeps reset.
        return [vector[8:],vector[:8]]+[[0]*8 for _ in range(6)]


@lru_cache(512)
def skipped(total,hist):
    # Multiplying by 4 per skipped current variable, and by (3+z) per
    # skipped reference variable, z recording the number of reference zeros.
    return tuple(4**(total-hist)*comb(hist,k)*3**(hist-k) for k in range(hist+1))


def rowweights(height):
    # Full assignments with z zero references share this integer weight.
    # The row mixture is over t=0..height-1, with denominator height * 4^(8*height).
    return [sum(4**(8*(height-1-t))*((4**t-1)//3)**(8-z) for t in range(height))
            for z in range(9)]


def evaluate(dd,roots,weights,height):
    m = len(roots)
    count = [0]*m
    modal = norm = pair = 0
    by_level = [{} for _ in range(17)]
    weight = rowweights(height)
    domain = height*4**(8*height)
    mass = sum(weights)

    def push(state,polynomial,start,delta):
        end = min(dd.level[i] for i in state)
        h = sum(j>=8 for j in dd.order[start:end])
        if state not in by_level[end]:
            dd.bill("joint_coordinates",m)
            by_level[end][state] = [0]*(1+sum(j>=8 for j in dd.order[:end]))
        target = by_level[end][state]
        coefs = skipped(end-start,h)
        for i,c in enumerate(polynomial):
            if c:
                for j,f in enumerate(coefs):
                    target[i+j+delta] += c*f

    push(roots,(1,),0,0)
    for k,states in enumerate(by_level):
        for state,poly in states.items():
            if k<16:
                for v in range(4):
                    nxt = tuple(dd.split(i,k,v) for i in state)
                    push(nxt,poly,k+1,int(v==0 and dd.order[k]>=8))
                continue
            volume = sum(a*b for a,b in zip(poly,weight,strict=True))
            norm += volume
            votes = [0]*4
            for answer,n in zip(state,weights,strict=True):
                votes[answer] += n
            modal += max(votes)*volume
            pair += sum(v*v for v in votes)*volume
            for j,answer in enumerate(state):
                count[j] += votes[answer]*volume
        states.clear()
    if norm!=domain or not max(count)<=modal<=domain*mass:
        raise ArithmeticError("profile mass")
    return count,modal,pair,domain*mass


def solve(bank,masses=None,height=24,cap=300000):
    """Exact expected cell accuracy with respect to the supplied finite bank.

    Bank entries are (law,pairs,leaves[,flip]), default flip zero. Supply one positive integer
    weight per named entry, or omit masses for equiprobable entries.
    Duplicated names add mass. cap limits abstract work, not seconds.
    """
    require(type(height) is int and 1<=height<=64 and type(cap) is int and 1<=cap<=3000000)
    require(0<len(bank)<=100000)
    rows = [normalize(v) for v in bank]
    w = [1]*len(rows) if masses is None else list(masses)
    require(len(w)==len(rows) and all(type(i) is int and i>0 for i in w))
    result = dict(scope="supplied_bank",complete=False,entries=len(rows),height=height,
                  weight=sum(w),distinct=None,selected=None,best=None,unrestricted=None,
                  gap=None,pair_disagreement=None,exact=None,witness=None)
    dd = Diagram(rows,cap)
    try:
        first,group = {},Counter()
        for i,row in enumerate(rows):
            root = dd.build(row)
            first.setdefault(root,i)
            group[root] += w[i]
        roots = tuple(group)
        result["distinct"] = len(roots)
        if len(roots)>1:
            result["witness"] = dict(indices=[first[r] for r in roots[:2]],
                                     sheet=dd.different(*roots[:2]))
        counts,upper,pair,d = evaluate(dd,roots,list(group.values()),height)
        best = max(counts)
        result.update(complete=True,selected=first[roots[counts.index(best)]],best=best/d,
                      unrestricted=upper/d,gap=(upper-best)/d,
                      pair_disagreement=(d*sum(w)-pair)/(d*sum(w)),
                      exact=dict(best=best,unrestricted=upper,denominator=d))
    except Budget:
        pass
    result.update(work=dd.work,counters=dict(dd.stats))
    return result
