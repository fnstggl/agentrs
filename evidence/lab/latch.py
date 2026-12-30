"""Transfer induced partitions to hidden-state updates. No examiner imports."""
from itertools import combinations
from random import Random
import numpy as np
from .relay import orbit,signature
from .graph import Program
from .policy import investigate,STOP
from .schema import View,Goal


def essential(m):
    return 3<=m.bit_count()<=5 and all(any((m>>j ^ m>>(j^p))&1 for j in range(8))
                                          for p in (1,2,4))


# Each hypothesis has one interior signal and one delayed state bit.
# Fix interior orientation by choosing bit 0 = 0. The root can absorb a flip.
MASKS=[m for m in range(256) if essential(m)]
INNER=[(m,a,b,c,6-a-b-c) for m in MASKS if not m&1
       for a,b,c in combinations(range(4),3)]
CANON=np.repeat([min(orbit(m)) for m,*_ in INNER],len(MASKS))
GRAPHS=np.array([(*p,t) for p in INNER for t in MASKS],np.int32)


def lut():
    inner,a,b,c,d,out=GRAPHS.T
    def address(x):
        j=((x>>a&1)<<2)+((x>>b&1)<<1)+(x>>c&1)
        return ((inner>>j&1)<<2)+((x>>d&1)<<1)
    return np.array([[(out>>(address(x)+s))&1 for s in (0,1)]
                     for x in range(16)],np.uint8)


TRANS=lut()
ALL=np.arange(len(GRAPHS))
FEE=1


def weights(parts):
    # A mixture prior can abandon every learned component when contradicted.
    q=np.isin(CANON,parts)
    return np.ones(len(q)) if not q.any() else 1.+q*(len(q)/q.sum())


def predict(ids,word):
    s=0
    for x in word:
        s=TRANS[x,s,ids]
    return s


def narrow(ids,sample):
    n=0
    for x,y in sample:
        n+=len(ids)*len(x)
        ids=ids[predict(ids,x)==y]
    return ids,n


def terminal(g,w):
    if g is None:
        return w[-1]&1
    m,a,b,c,d,t=g
    s=0
    for x in w:
        z=m>>(4*(x>>a&1)+2*(x>>b&1)+(x>>c&1))&1
        s=t>>(4*z+2*(x>>d&1)+s)&1
    return s


def simple(data):
    return len({y^(w[-1]&1) for w,y in data})==1


def readout(g,data):
    votes=[0,0]
    for w,y in data:
        votes[terminal(g,w)]+=2*y-1
    return [int(v>0) for v in votes]


def compile_graph(g,labels):
    if g is None:
        return Program(dict(initial=[],nodes=[['input'],['gather',0,
            [labels[x&1] for x in range(16)]]],out=1)).dump()
    nodes=[]
    def node(*args):
        nodes.append(list(args))
        return len(nodes)-1
    def bit(p):
        return node('gather',0,[x>>p&1 for x in range(16)])
    def gate(t,i,j,k):
        h=node('combine',node('affine',i,4,0),node('affine',j,2,0))
        return node('gather',node('combine',h,k),[t>>x&1 for x in range(8)])
    m,a,b,c,d,t=g
    node('input')
    z=gate(m,bit(a),bit(b),bit(c))
    h=gate(t,z,bit(d),node('read',0))
    node('write',0,h)
    out=node('gather',h,labels)
    return Program(dict(initial=[0],nodes=nodes,out=out)).dump()


def choose(ids,prior,anchor):
    if not len(ids):
        return None
    if len(ids)==1:
        return GRAPHS[ids[0]].tolist()
    # Posterior expected mismatch on independent UNLABELLED rollouts.
    # Pick one executable graph, never deploy the mixture.
    y=np.array([predict(ids,w) for w in anchor],np.float64)
    p=prior[ids]/prior[ids].sum()
    loss=(1-2*(y@p))@y
    return GRAPHS[ids[np.argmin(loss.round(9))]].tolist()


def restart(prior,data,anchor):
    if simple(data):
        return None,0,1
    ids,n=narrow(ALL,data)
    return choose(ids,prior,anchor),n,len(ids)


class Split:
    def value(self,p):
        return 2*p*(1-p)


def buy(prior,initial,ask,anchor,seed,blind=False):
    if simple(initial):
        return None,[],dict(steps=0,remaining=1,anchors=0,forecast_steps=0)
    ids,steps=narrow(ALL,initial)
    snapshot=ids
    paid=[]
    forecasts=0
    for j in range(8):
        use=snapshot if blind else ids
        if len(use)<2:
            break
        rng=Random(f'offer/{seed}/{j}')
        pool=[tuple(rng.randrange(16) for _ in range(6)) for _ in range(48)]
        weights=prior[use]/prior[use].sum()
        y=[predict(use,w) for w in pool]
        probs=[float(weights@v) for v in y]
        forecasts+=len(use)*48*6
        view=View(tuple(enumerate(pool)),Goal(0,0),tuple((2,(j,)) for j in range(48))+
                  (STOP,),(FEE,)*48+(0,),8-j)
        scores=investigate(Split(),probs,view,lambda p,v,a:p[a[1][0]])
        act=max(scores,key=lambda a:(scores[a],a==STOP))
        if act==STOP:
            break
        k=act[1][0]
        w=list(pool[k])
        pre=dict(index=k,word=w,p=probs[k],net=scores[act],digest=signature([pool,probs]),
                 n=len(ids),votes=int(y[k].sum()),hypotheses=len(use))
        reply=ask(w)
        paid.append(pre)
        ids,count=narrow(ids,[(w,reply)])
        steps+=count
    return choose(ids,prior,anchor),paid,dict(steps=steps,remaining=len(ids),
            anchors=len(ids)*sum(map(len,anchor)) if len(ids)>1 else 0,forecast_steps=forecasts)
