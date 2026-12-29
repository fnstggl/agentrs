"""Learn a shared ranking procedure for variable-input graphs. All losses
are from fresh fits. Query labels are only available to the training host
and the independent scorer, after candidate generation."""
import argparse
import json
import time
import numpy as np
import torch
from panels import r,P,groups,AdaptiveMemory,history,KINDS
from swm2.v3gpu import routes as RT
from summarize import paired


@torch.no_grad()
def collect(seed,count,novel,mem):
    for j in range(0,count,4):
        g,R,y=groups(seed+j//4,min(count-j,4),novel)
        env=P.Study(r.bench(g,R,torch.arange(len(y))))
        s=P.Beliefs(env.inputs,mem)
        for step in range(7):
            if step in (0,1,3,6):
                graph=RT.induce(s,s.graphs())
                pair=RT.candidates(graph,s.b,s.x,s.y,s.on,s.b.asked)
                row={}
                for a,(x,p) in enumerate(pair):
                    sub=slice(128*a,128*(a+1))
                    prob=p[:,:,sub].gather(-1,y[:,None,sub,None].expand(-1,p.size(1),-1,1)).squeeze(-1)
                    row[f'x{a}']=x
                    row[f'l{a}']=-prob.clamp_min(np.log(1e-4)).mean(2)
                    row[f'm{a}']=-torch.logsumexp(prob-np.log(p.size(1)),1).clamp_min(np.log(1e-4)).mean(1)
                yield row
            if step<6:
                p=s.forecast()
                a=torch.ones_like(s.b.k)
                s.observe(a,*env.pay(a,6),p)


def dataset(seed,n,novel,mem):
    rows=list(collect(seed,n,novel,mem))
    return {k:torch.stack([torch.cat([d[k] for d in rows[t::4]]) for t in range(4)],1) for k in rows[0]}


def learn(d,seed=111,steps=400):
    torch.manual_seed(seed)
    net=RT.Ranker()
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    for i in range(steps):
        a=i%2
        x,l=d['x'+str(a)],d['l'+str(a)]
        r,t=torch.randint(len(x),(128,)),torch.randint(4,(128,))
        z=net(x[r,t])
        delta=l[r,t]-l[r,t].mean(1,keepdim=True)
        loss=nnloss(z,delta)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def nnloss(z,d):
    return torch.nn.functional.smooth_l1_loss(z,-d*5,beta=.3)+((z*4).softmax(1)*d).sum(1).mean()


@torch.no_grad()
def assess(train,data,m):
    results={}
    for side in ('0','1'):
        x,l=data['x'+side],data['l'+side]
        n,t,k=l.shape
        z=m(x.flatten(0,1)).reshape(n,t,k)
        choice=z.argmax(-1)
        cross=choice.view(-1,5,t)[:,[3,2,1,4,0]].reshape(n,t)
        pick=lambda i:l.gather(2,i[...,None]).squeeze(-1)
        fixed=train['l'+side].mean(0).argmin(1).expand(n,-1)
        arms=dict(routed=pick(choice),cross_rank=pick(cross),without_new_inputs=pick(z[:,:,:5].argmax(-1)),
                  fixed_rank=pick(fixed),cv=pick(x[:,:,:,0].argmax(-1)),uniform=data['m'+side],
                  keep=l[:,:,0],edit=l[:,:,1],compose=l[:,:,2],raw=l[:,:,3],split=l[:,:,4])
        for k,v in arms.items():
            results.setdefault(k,[]).append(v)
    loss={k:torch.stack(v).mean(0).numpy() for k,v in results.items()}
    means=lambda x:x.astype(float).mean(0).round(6).tolist()
    group=lambda v:v[:,-1].reshape(-1,5)
    return dict(curves={k:means(v) for k,v in loss.items()},by_kind={k:means(group(v)) for k,v in loss.items()},
                gain_95={k:paired(group(v-loss['routed']).mean(1)) for k,v in loss.items()},
                gain_excluding_unrelated_95={k:paired(group(v-loss['routed'])[:,:4].mean(1)) for k,v in loss.items()},
                columns=list(loss),rows=np.stack([group(v).mean(1) for v in loss.values()],1).astype(float).round(6).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('seed',type=int)
    p.add_argument('n',type=int)
    p.add_argument('--novel',action='store_true')
    args=p.parse_args()
    tic=time.process_time()
    d=dataset(args.seed,args.n,args.novel,AdaptiveMemory().fit(history()))
    np.savez_compressed(args.out,cpu_s=time.process_time()-tic,seed=args.seed,**{k:v.numpy() for k,v in d.items()})
