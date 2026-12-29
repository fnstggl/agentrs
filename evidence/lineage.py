"""Can a learned training signal improve another training signal?

An editor emits candidate-example weights for a ranker's training loss.
Its gradient passes through the actual updates of a freshly initialized
ranker. At the outer level a frozen ancestor weights the ranker's next
independent task losses, thereby teaching its successor. In the control
the teacher is fixed at their common parent for the same practice stream.
This is a bounded algorithm experiment, not an end-to-end RSI result.
"""
import argparse
import copy
import json
import time
import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from compare_routes import load
from swm2.v3gpu.routes import Ranker
from summarize import paired


class Editor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(22,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x,z,l,neutral=False):
        gain=5*(l.mean(1,keepdim=True)-l)
        # Inputs consist only of training diagnostics and observed costs.
        f=torch.cat([x,z.detach()[...,None],gain[...,None]],-1)
        val=2*torch.tanh(self.net(f).squeeze(-1))
        weights=val.exp()
        if neutral:
            weights=1+0*weights
        err=nn.functional.smooth_l1_loss(z,gain,beta=.35,reduction='none')
        return (weights*err).sum()/weights.sum()


class Other(nn.Module):
    """Different, pointwise recipient. Has no cross-candidate pooling."""
    def __init__(self):
        super().__init__()
        self.seq=nn.Sequential(nn.Linear(20,64),nn.Tanh(),nn.Linear(64,1))

    def forward(self,x):
        return self.seq(x).squeeze(-1)


def task(d,rng,a,group):
    b=torch.randint(0,len(group),(48,),generator=rng)
    i=group[b]*5+torch.randint(0,5,(48,),generator=rng)
    j=torch.randint(0,4,(48,),generator=rng)
    return d['x'+str(a)][i,j],d['l'+str(a)][i,j]


def adapt(editor,net,batches,grad):
    p=dict(net.named_parameters())
    for x,l in batches:
        z=functional_call(net,p,x)
        loss=editor(x,z,l)
        g=torch.autograd.grad(loss,tuple(p.values()),create_graph=grad)
        p={k:v-.2*d for (k,v),d in zip(p.items(),g)}
        if not grad:
            p={k:v.detach().requires_grad_() for k,v in p.items()}
    return p


def practice(parent,teacher,d,seed,n=56):
    e=copy.deepcopy(parent)
    fixed=copy.deepcopy(teacher).requires_grad_(False)
    opt=torch.optim.AdamW(e.parameters(),lr=.01)
    rng=torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    ng=len(d['x0'])//5
    for t in range(n):
        # Disjoint donor sets for teaching the ranker and judging its update.
        train,exam=torch.randperm(ng,generator=rng).chunk(2)
        net=Ranker()
        p=adapt(e,net,[task(d,rng,(t+j)%2,train) for j in range(4)],True)
        x,l=task(d,rng,t%2,exam)
        z=functional_call(net,p,x)
        val=fixed(x,z,l)
        opt.zero_grad()
        val.backward()
        nn.utils.clip_grad_norm_(e.parameters(),1.)
        opt.step()
    return e


def score(editor,net,batches,test):
    p=adapt(editor,net,batches,False)
    out=[]
    with torch.no_grad():
        for a in '01':
            x,l=test['x'+a][:,-1],test['l'+a][:,-1]
            pick=functional_call(net,p,x).argmax(1)
            out.append(l.gather(1,pick[:,None]).squeeze(1))
    return torch.stack(out).mean(0).reshape(-1,5).mean(1).numpy()


def run(dev,rec,test,start,replications):
    results=[]
    for line in range(replications):
        t=time.process_time()
        key=start+1000*line
        torch.manual_seed(key)
        uniform=Editor()
        init=practice(uniform,uniform,dev,key)
        editors={'uniform':uniform,'I0':init}
        recursed=practised=init
        elapsed={}
        for j in range(1,4):
            for name in ['practised','descendant']:
                tic=time.process_time()
                if name=='practised':
                    practised=practice(practised,init,dev,key+j)
                    editors[name+str(j)]=practised
                else:
                    recursed=practice(recursed,recursed,dev,key+j)
                    editors[name+str(j)]=recursed
                elapsed[name+str(j)]=time.process_time()-tic
        data={}
        for arch in (Ranker,Other):
            losses=[]
            for k in range(8):
                seed=key+40+k
                torch.manual_seed(seed)
                rng=torch.Generator().manual_seed(seed)
                batches=[task(rec,rng,j%2,torch.arange(len(rec['x0'])//5)) for j in range(24)]
                net=arch()
                losses.append(np.stack([score(e,net,batches,test) for e in editors.values()]))
            M=np.stack(losses)
            # With a common first-generation teacher this must be identical.
            assert np.array_equal(M[:,2],M[:,3])
            data[arch.__name__]=dict(by_start=M.mean(2).astype(float).round(7).tolist(),
                by_donor=M.mean(0).astype(float).round(7).tolist(),
                mean=dict(zip(editors,M.mean((0,2)).astype(float).round(7).tolist())),
                practiced_minus_descendant=paired((M[:,-2]-M[:,-1]).mean(0)),
                frozen_minus_descendant=paired((M[:,1]-M[:,-1]).mean(0)),
                equal_weight_minus_descendant=paired((M[:,0]-M[:,-1]).mean(0)))
        results.append(dict(seed=key,train_cpu_s=elapsed,cpu_s=time.process_time()-t,data=data))
        print(line,[(k,v['practiced_minus_descendant']) for k,v in data.items()],flush=True)
    return dict(columns=list(editors),runs=results,
                practice_recipient_eval_seeds=[int(d['seed']) for d in (dev,rec,test)],
                shared_collection_s=[float(d['cpu_s']) for d in (dev,rec,test)])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('practice')
    parser.add_argument('recipient')
    parser.add_argument('test')
    parser.add_argument('out')
    parser.add_argument('--starts',type=int,default=3)
    args=parser.parse_args()
    rep=run(load(args.practice),load(args.recipient),load(args.test),940001,args.starts)
    with open(args.out,'w') as f:
        json.dump(rep,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
