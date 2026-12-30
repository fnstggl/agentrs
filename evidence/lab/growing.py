"""Distribution over bounded conditional programs. No imports of the host.
The posterior predictive distribution drives purchases. Only one generated
graph is delivered, with unique leaf addresses and no mixture at refit.
"""
from itertools import product
import numpy as np
from .graph import check
from .layer_rule import N


# A context is the ordered list of predicates on a path. Share descendant
# computations across all programs containing this exact context.
LAYERS=[[()]]
for depth in range(2):
    LAYERS.append([path+((j,value),) for path in LAYERS[-1]
                   for j in range(N) if j not in dict(path) for value in (0,1)])
FREE=[np.array([[j for j in range(N) if j not in dict(path)] for path in layer]) for layer in LAYERS]
X=((np.arange(1<<N)[:,None]>>np.arange(N))&1).astype(np.int8)
MATCH=[np.ones((1<<N,1),bool)]
for d in range(2):
    hit=X[:,FREE[d]]
    MATCH.append((MATCH[-1][:,:,None,None] & (hit[:,:,:,None]==np.arange(2))).reshape(len(X),-1))
ALL=np.vstack([X.T,1-X.T])


class Belief:
    def __init__(self):
        self.ok=[np.ones((len(layer),2*N),bool) for layer in LAYERS]
        self.count=0
        self.checks=0

    def hear(self,x,y):
        for a,match in zip(self.ok,MATCH):
            a[match[x]]&=ALL[:,x]==y
            self.checks+=int(match[x].sum())*2*N
        self.count+=1

    @classmethod
    def batch(cls,rows):
        b=cls()
        x,y=map(np.asarray,zip(*rows))
        bad=(ALL[:,x]!=y).astype(np.int32)
        for a,match in zip(b.ok,MATCH):
            a[:]=(match[x].astype(np.int32).T@bad.T)==0
        b.count=len(rows)
        return b

    def compute(self,prior,offers=None):
        split,positive=prior
        likelihood=best=None
        picks=[]
        predictions=None
        for d in (2,1,0):
            f=FREE[d]
            m,k=f.shape
            p=0 if d==2 else split
            weight=np.zeros_like(self.ok[d],float)
            np.put_along_axis(weight,f,(1-p)*positive/k,axis=1)
            np.put_along_axis(weight,N+f,(1-p)*(1-positive)/k,axis=1)
            weight*=self.ok[d]
            if d==2:
                scores=weight
                likelihood=weight.sum(1)
            else:
                combine=lambda a: a.reshape(m,k,2).prod(2)*(p/k)
                scores=np.column_stack((weight,combine(best)))
                likelihood=weight.sum(1)+combine(likelihood).sum(1)
            best=scores.max(1)
            picks.append(scores.argmax(1))
            if offers is not None:
                # Sum unnormalized mass of programs giving 1 on each offer.
                # Only the observed branch needs an extra restriction.
                base=weight@ALL[:,offers]
                if d!=2:
                    child=predictions.reshape(m,k,2,-1)
                    hit=X[offers][:,f].transpose(1,2,0)
                    y=last.reshape(m,k,2,1)
                    extra=np.where(hit,child[:,:,1]*y[:,:,0],child[:,:,0]*y[:,:,1])
                    base+=extra.sum(1)*(p/k)
                predictions=base
                last=likelihood
        check(likelihood[0]>0)
        return float(likelihood[0]),picks[::-1],None if offers is None else predictions[0]/likelihood[0]

    def graph(self,prior):
        likelihood,picks,_=self.compute(prior)
        paths=[]
        def node(d,i):
            a=int(picks[d][i])
            if a<2*N:
                # The sign is a fitted quantity, not part of the exported graph.
                j=2*len(paths)
                paths.append((LAYERS[d][i],a))
                return [a%N,j,j+1]
            pos=a-2*N
            left=2*(i*FREE[d].shape[1]+pos)
            return [int(FREE[d][i,pos]),node(d+1,left),node(d+1,left+1)]
        return node(0,0),paths,likelihood


def calibrate(episodes):
    grid=list(product((.1,.35,.6,.9),(.1,.5,.9,.99)))
    models=[Belief.batch(rows) for rows in episodes]
    score=[sum(np.log(b.compute(prior)[0]) for b in models) for prior in grid]
    return grid[int(np.argmax(score))],list(zip(grid,map(float,score)))


def sample_programs(prior,rng,count,offers):
    # Scripts cannot condition on recipient feedback. Train on draws from
    # the same selected prior, with no access to target software.
    def new(available,d):
        k=int(rng.choice(available))
        if d==2 or rng.random()>=prior[0]:
            return X[offers,k]^int(rng.random()>prior[1])
        left=[v for v in available if v!=k]
        return np.where(X[offers,k],new(left,d+1),new(left,d+1))
    return np.stack([new(list(range(N)),0) for i in range(count)])


def plan(prior,rng):
    offers=rng.choice(len(X),512,replace=False)
    y=sample_programs(prior,rng,1024,offers)
    hist=np.zeros(len(y),int)
    route=[]
    for t in range(8):
        score=np.zeros(len(offers))
        for group in np.unique(hist):
            m=hist==group
            n=y[m].sum(0)
            score+=n*(m.sum()-n)
        score[route]=-1
        a=int(score.argmax())
        route.append(a)
        hist=hist*2+y[:,a]
    return offers[route].tolist()


def expand(belief,prior,tree,queries):
    """Add one conditional test per uncertain leaf, chosen without future labels."""
    prob=belief.compute(prior,queries)[2]
    values=X[queries]
    extra=[]
    def visit(t,at,used):
        if isinstance(t,int):
            if len(at)<2:
                return t
            # Between-group forecast variance within this leaf. No posterior
            # probabilities, donor outputs or labels retained in the graph.
            x=values[at]
            x=x-x.mean(0)
            w=x.T@(prob[at]-prob[at].mean())
            var=w*w/np.maximum(1e-9,(x*x).sum(0))
            var[used]=0
            j=int(var.argmax())
            if var[j]<1e-10:
                return t
            extra.append(t)
            return [j,t,width+len(extra)-1]
        j,a,c=t
        v=values[at,j]
        return [j,visit(a,at[v==0],used+[j]),visit(c,at[v==1],used+[j])]
    def count(t):
        return 1 if isinstance(t,int) else count(t[1])+count(t[2])
    width=count(tree)
    return visit(tree,np.arange(len(queries)),[]),extra


def pooled_fit(tree,extra,rows):
    from .layer_rule import route
    width=1+max([route(tree,int(x)) for x in range(1<<N)])-len(extra)
    counts=np.zeros(width+len(extra),int)
    for x,y in rows:
        counts[route(tree,x)]+=2*y-1
    for i,t in enumerate(extra,width):
        total=counts[t]+counts[i]
        if counts[i]==0:
            counts[i]=total
        if counts[t]==0:
            counts[t]=total
    return (counts>0).astype(int).tolist()
