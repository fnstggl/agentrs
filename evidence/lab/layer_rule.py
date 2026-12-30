"""Generate sparse input dependencies and context-specific read paths from bit outcomes."""
from functools import lru_cache
from .graph import Program,check,index
import numpy as np

N=12
FULL=(1<<N)-1


@lru_cache(None)
def bits(mask):
    return tuple(j for j in range(N) if (mask>>j)&1)


class Conflicts:
    def __init__(self,limit=5):
        self.supports=[0]
        self.rows=[]
        self.witness={}
        self.tried=0
        self.rejected=0
        self.limit=limit

    def add(self,x,y):
        index(x,1<<N)
        index(y,2)
        # Each opposite-answer pair certifies that some changed input matters.
        for j,(v,b) in enumerate(self.rows):
            if b==y:
                continue
            d=x^v
            check(d)
            if d in self.witness:
                continue
            self.witness[d]=(j,len(self.rows))
            keep=[]
            more=set()
            for s in self.supports:
                if s&d:
                    keep.append(s)
                else:
                    self.tried+=d.bit_count()
                    if s.bit_count()<self.limit:
                        more.update(s|1<<i for i in bits(d))
            # An extension of one minimal set cannot strictly contain
            # an extension of another adding a different member of d.
            insert=[s for s in more if not any(a&s==a for a in keep)]
            self.supports=keep+insert
        self.rows.append((x,y))
        self.supports.sort(key=lambda s:(s.bit_count(),s))
        check(self.supports)

    def choose(self):
        # Favor common outcomes when multiple descriptions are equally short.
        return best(self.supports,self.rows)


def best(pool,rows):
    def score(s):
        a={(x&s) for x,y in rows}
        return s.bit_count(),-len(a),s
    return min(pool,key=score)


def cold(rows):
    # Reconstruct all minimally consistent sets by a separate batch algorithm.
    masks=np.arange(1<<N)
    for x,y in rows:
        d=np.array([x^v for v,b in rows if b!=y],int)
        masks=masks[((masks[:,None]&d)!=0).all(1)]
    ok=set(map(int,masks))
    return sorted((m for m in ok if m.bit_count()<=5 and
                  not any((m^(1<<i)) in ok for i in bits(m))),key=lambda m:(m.bit_count(),m))


def build(mask,rows,compress=True):
    """Locate conditional branches, emit only tests and unique leaf addresses.
    A pure branch can merge only with evidence on both sides of each remaining input.
    """
    leaves=[]
    def make(s,data):
        if not s or (compress and data and len(set(y for x,y in data))==1
                and all(len({x>>j&1 for x,y in data})==2 for j in bits(s))):
            leaves.append(len(leaves))
            return leaves[-1]
        def split(j):
            return [[p for p in data if p[0]>>j&1==v] for v in (0,1)]
        def impurity(j):
            return sum(sum(y for x,y in a)*sum(1-y for x,y in a)/max(1,len(a)) for a in split(j)),j
        k=min(bits(s),key=impurity)
        return [k,*[make(s^(1<<k),a) for a in split(k)]]
    return make(mask,rows)


def compile_rule(tree,head):
    # Input is one public bit at a time in external order. Evaluate after twelve.
    nodes=[['input'],['read',0],['affine',1,1,1],['write',0,2]]
    regs={}
    def op(*args):
        nodes.append(list(args))
        return len(nodes)-1
    def walk(t):
        if type(t) is int:
            return op('constant',t)
        k,l,r=t
        if k not in regs:
            j=len(regs)+1
            z=op('read',j)
            reg=op('select',op('compare',1,op('constant',k)),0,z)
            op('write',j,reg)
            regs[k]=op('compare',z,op('constant',0))
        return op('select',regs[k],walk(l),walk(r))
    out=op('gather',walk(tree),head)
    return Program(dict(nodes=nodes,initial=[0]*(1+len(regs)),out=out))


def route(t,x):
    while type(t)!=int:
        t=t[1+(x>>t[0]&1)]
    return t


def fit(t,rows):
    def leaves(t):
        return [t] if type(t)==int else leaves(t[1])+leaves(t[2])
    counts=[0]*(1+max(leaves(t)))
    for x,y in rows:
        counts[route(t,x)]+=2*y-1
    return [int(n>0) for n in counts]


def words(x):
    return [(x>>i)&1 for i in range(N)]+[0]


def candidates(c,rng,count=64):
    # Split the shortest extant counterexamples and include unrelated exploration.
    offered=set()
    old={x for x,y in c.rows}
    for d,(i,j) in sorted(c.witness.items(),key=lambda z:z[0].bit_count()):
        if d.bit_count()<=1:
            continue
        h=list(bits(d))
        rng.shuffle(h)
        m=sum(1<<k for k in h[:len(h)//2])
        for k in (i,j):
            x=c.rows[k][0]^m
            if x not in old:
                offered.add(x)
        if len(offered)>=count//2:
            break
    while len(offered)<count:
        x=int(rng.integers(1<<N))
        if x not in old:
            offered.add(x)
    return sorted(offered)


def forecast(c,words):
    pool=np.array(c.supports)
    p=np.array([1./(6**s.bit_count()) for s in c.supports])
    p/=p.sum()
    y=np.full((len(words),len(pool)),.5)
    xs=np.asarray(words)[:,None]
    for x,b in c.rows:
        y[((xs^x)&pool)==0]=b
    known=(y!=.5)@p
    avg=y@p
    return np.stack([4*avg*(1-avg),known],1),y,p


def shortest(rows,depth=4):
    """Batch control. Exact minimum leaf count on observed rows within a depth bound."""
    m=(1<<len(rows))-1
    positive=sum(y<<i for i,(_,y) in enumerate(rows))
    masks=[sum((x>>j&1)<<i for i,(x,y) in enumerate(rows)) for j in range(N)]
    visits=0
    @lru_cache(None)
    def search(ids,left):
        nonlocal visits
        visits+=1
        if ids&positive in (0,ids):
            return 1,None
        best=99,None
        if left:
            for j,v in enumerate(masks):
                r=v&ids
                if not r or r==ids:
                    continue
                n,a=search(ids^r,left-1)
                if n>=best[0]-1:
                    continue
                k,b=search(r,left-1)
                if n+k<best[0]:
                    best=(n+k,(j,a,b))
                if best[0]==2:
                    break
        return best
    n,t=search(m,depth)
    seq=[]
    def make(t):
        if t is None:
            seq.append(len(seq))
            return seq[-1]
        return [t[0],make(t[1]),make(t[2])]
    return (make(t) if n<99 else None),visits
