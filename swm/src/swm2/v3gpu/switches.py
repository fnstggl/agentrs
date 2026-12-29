"""An alternative graph generator for discrete machine inputs. No provided
operations, feature assignments, or initial donor. Construct subsets and
compile them into a lookup graph whose values are learned at deployment.
The optional mixer has the same interface as for continuous operations.
"""
from dataclasses import dataclass
from itertools import combinations
from types import SimpleNamespace
import torch
from . import routes as RT, integrate as IM


class Host:
    def __init__(self,x,y,pool,labels,ask):
        self.x,self.y,self.pool,self.ask=x,y,pool,ask
        self._labels=labels
        self.available=torch.ones(len(pool),dtype=torch.bool)

    def buy(self,i):
        if not self.available[i]:
            raise ValueError('already purchased')
        self.available[i]=False
        self.x=torch.cat((self.x,self.pool[i:i+1]))
        self.y=torch.cat((self.y,self._labels[i:i+1]))
        return self.y[-1]


def language(d,depth=4):
    # Every variable subset up to the resource limit. No truth-table values.
    return torch.stack([torch.tensor([2**s.index(j) if j in s else 0 for j in range(d)])
                        for k in range(1,depth+1) for s in combinations(range(d),k)])


def read(rows,x,y,q):
    # Independent symmetric Beta(1/4,1/4) prior for each reachable leaf.
    # The rows specify the address circuit, not the output bits.
    code=rows@x.T
    loc=rows@q.T
    count=torch.zeros(len(rows),int(rows.sum(1).max())+1,2)
    for v in [0,1]:
        count[:,:,v].scatter_add_(1,code,(y==v).float()[None].expand_as(code))
    post=count+.25
    pick=lambda i:post.gather(1,i[...,None].expand(-1,-1,2))
    loo=pick(code)-torch.nn.functional.one_hot(y,2).float()
    norm=lambda h:h/h.sum(-1,keepdim=True)
    # Marginal likelihood integrates over every unobserved table entry.
    logp=(torch.lgamma(post).sum(-1)-torch.lgamma(post.sum(-1))-
          (2*torch.lgamma(torch.tensor(.25))-torch.lgamma(torch.tensor(.5)))).sum(1)
    size=(rows!=0).sum(1)
    logp-=torch.bincount(size)[size].float().log()
    return norm(loo).log(),norm(pick(loc)),logp


def features(rows,x,y):
    jack,_,logp=read(rows,x,y,x[:1])
    f=RT.evidence(jack[None],y[None],torch.ones(1,len(y),dtype=torch.bool),
                  torch.ones(1,2,dtype=torch.bool))
    n=len(rows)
    tag=torch.zeros(1,n,5)
    tag[:,:,4]=1
    extra=torch.tensor([len(y)/32,.5,1.]).expand(1,n,3)
    return torch.cat((f,f,tag,extra),-1),logp


def entropy(p):
    return -(p*p.clamp_min(1e-12).log()).sum(-1)


def choose(rows,x,y,pool,available,policy):
    _,prob,l=read(rows,x,y,pool)
    w=l.softmax(0)
    p=torch.einsum('h,hqc->qc',w,prob)
    score=entropy(p)
    if policy=='information':
        # Information about which graph is appropriate, discount
        # uncertainty shared by all candidate graphs.
        score-=w@entropy(prob)
    elif policy=='passive':
        score=-torch.arange(len(pool)).float()
    elif policy!='entropy':
        raise ValueError(policy)
    i=int(score.masked_fill(~available,-torch.inf).argmax())
    return i,p[i],float(score[i])


@dataclass
class Circuit:
    edges: torch.Tensor
    weights: torch.Tensor
    scales: torch.Tensor


def build(rows,x,y,agent):
    f,l=features(rows,x,y)
    if agent is None:
        w,t=l.log_softmax(0),torch.ones_like(l)
    elif agent=='single':
        w,t=torch.full_like(l,-torch.inf),torch.ones_like(l)
        w[l.argmax()]=0
    elif agent=='jackknife':
        w,t=(f[0,:,0]*len(y)).log_softmax(0),torch.ones_like(l)
    else:
        a,b=agent(f)
        w,t=a[0],b[0]
    return Circuit(rows.clone(),w,t)


@torch.no_grad()
def run(agent,env,policy,budget):
    assert len(env.y)==8 and 0<=budget<=24
    if isinstance(agent,Capacity):
        return grow(agent,env,policy,budget)
    rows=language(env.x.shape[1])
    trace=[]
    for _ in range(budget):
        i,p,value=choose(rows,env.x,env.y,env.pool,env.available,policy)
        reply=env.buy(i)
        trace.append((i,p.tolist(),value,int(reply)))
    return build(rows,env.x,env.y,agent),trace,SimpleNamespace(paid=len(trace))


def deploy(art,env,judge):
    if isinstance(art,MapGraph):
        result=compile_again(art,env)
        return result if judge is None else -result.gather(1,judge[:,None]).squeeze(-1)
    _,p,_=read(art.edges,env.x,env.y,env.ask)
    result=IM.combine(p[None].log(),(art.weights[None],art.scales[None]))[0]
    return result if judge is None else -result.gather(1,judge[:,None]).squeeze(-1)


@dataclass
class Capacity:
    start: int
    limit: int


@dataclass
class MapGraph(Circuit):
    pass


def posterior(rows,x,y,q):
    """Bayesian inference over deterministic lookup programs with iid
    Bernoulli leaves. Discard inconsistent programs. Include an independent
    fair-coin fallback with the same mass as one whole width."""
    c=rows@x.T
    size=(rows!=0).sum(1)
    # -1 is unseen. A table cell cannot contain two distinct labels.
    v=torch.full((len(c),1<<int(size.max())),-1,dtype=torch.int64)
    v.scatter_reduce_(1,c,y[None].expand_as(c),'amax')
    ok=(v.gather(1,c)==y).all(1)
    bits=(v>=0).sum(1)
    score=-bits.float()*0.6931471805599453-torch.bincount(size)[size].float().log()
    score[~ok]=-torch.inf
    ids=ok.nonzero().flatten()
    addr=rows[ids]@q.T
    answer=v[ids].gather(1,addr).float()
    p=torch.where(answer<0,.5,answer)
    weights=torch.cat((score[ids],p.new_tensor([-len(y)*0.6931471805599453]))).softmax(0)
    pred=weights[:-1]@p+weights[-1]*.5
    return pred,weights,ids,p


def grow(cap,env,policy,budget):
    """Admit a wider layer of graphs if the existing ones cannot explain
    purchased observations. Expansion never looks at the exam labels."""
    d=env.x.size(1)
    width=cap.start
    rows=language(d,width)
    history=[]
    touched=0
    for t in range(budget+1):
        while True:
            pred,w,ids,p=posterior(rows,env.x,env.y,env.pool)
            touched+=len(rows)
            if width>=cap.limit or len(ids):
                break
            width+=1
            rows=language(d,width)
        if t==budget:
            break
        values=entropy(torch.stack((pred,1-pred),1))
        if policy=='information':
            values-=0.6931471805599453*(w[:-1]@(p==.5).float()+w[-1])
        elif policy=='passive':
            values=-torch.arange(len(pred)).float()
        elif policy!='entropy':
            raise ValueError(policy)
        i=int(values.masked_fill(~env.available,-torch.inf).argmax())
        forecast=[1-float(pred[i]),float(pred[i])]
        reply=env.buy(i)
        history.append((i,forecast,float(values[i]),int(reply),width,len(ids)))
    return MapGraph(rows[ids],w,None),history,SimpleNamespace(width=width,touched=touched)


def compile_again(art,env):
    # Freshly fit the chosen graph leaves. The probabilistic weight of
    # each selected program was exported. The last is the unknown model.
    c=art.edges@env.x.T
    if len(c):
        v=torch.full((len(c),int(art.edges.sum(1).max())+1),-1,dtype=torch.int64)
        v.scatter_reduce_(1,c,env.y[None].expand_as(c),'amax')
        assert (v.gather(1,c)==env.y).all()
        z=v.gather(1,art.edges@env.ask.T)
        prob=art.weights[:-1]@torch.where(z<0,.5,z.float())+art.weights[-1]*.5
    else:
        prob=torch.full((len(env.ask),),.5)
    return torch.stack([1-prob,prob],1).clamp_min(1e-7).log().log_softmax(1)
