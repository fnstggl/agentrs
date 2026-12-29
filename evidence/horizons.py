"""Diagnose fitted-value overestimation and learn an alternative schedule
from entire practice curves. Separate the value of labels from the value
of a decision to buy. No task IDs or evaluation targets in the policy."""
import argparse
import json
import time
import torch
import numpy as np
from policy import train,branch_values,trajectories,tensors,PRICE
from live import make,r,P,groups,AdaptiveMemory,history,paired
from compare_routes import load
from routing import learn


def plan(log, reader):
    # Training paths randomized their preference for each side and never
    # used outcomes to choose the next lot. Estimate utility conditional
    # on how many lots were obtained on each side, marginalizing the order.
    # Use both forks and shrink sparse cells toward the mean at that step.
    x,l,u,v=trajectories(tensors(log))
    z,f=branch_values(reader,x,u)
    pick=lambda val,p:val.gather(-1,p.argmax(-1,keepdim=True)).squeeze(-1)
    stop=pick(l,z)[:,0]
    cost=pick(v,f)
    output=[]
    for p in [0.,.5,1.]:
        m=x[:,0,0]==p
        diff=(stop[m,None,None]-cost[m])
        options=[(0.,0,0)]
        for t in range(1,7):
            counts=(u[m,t-1,:,3]*6).round().long()
            for outside in range(t+1):
                gain=diff[:,t-1][counts==outside]
                if not len(gain):
                    continue
                mu=(gain.sum()+20*diff[:,t-1].mean())/(len(gain)+20)
                options.append((float(mu)-t*PRICE,t-outside,outside))
        output.append(max(options))
    return output


class Dose:
    """Learned allocation based solely on query distribution. The reader
    and graph still receive true paid observations."""
    def __init__(self,agent,schedule,builder=None):
        self.agent,self.schedule,self.builder=agent,schedule,builder

    def step(self,s,features,h,policy,t,budget,live):
        mode,_,h=self.agent.step(s,features,h,'live',t,budget,live)
        q=1-s.out if policy=='cross' else s.out
        idx=(q*2).round().long()
        _,near,far=torch.tensor(self.schedule,device=q.device)[idx].T
        action=torch.where(t<far,1,torch.where(t<near+far,0,-1))
        if policy=='overlap':
            action=(s.out>=.5).long()
        return mode,action,h


@torch.no_grad()
def evaluate(agent,mem,g,R,y,policy):
    env=make(g,R)
    label=torch.cat((y[:,:128],y[:,128:]),0)
    graph,tr,s=r.E.research_episode(agent,env,6,None,policy=policy,memory=mem)
    loss=r.E.deploy(graph,env,None,None,label).mean(1)
    a=tr[0]['action'] if tr else torch.full_like(s.b.k,-1)
    n=env.actions.sum(1)
    assert (n==s.count.sum(1)).all() and (env._on.sum(1)==8+4*n).all()
    return torch.stack([loss,loss+n*PRICE,n,a],1).reshape(2,-1,5,4).permute(1,0,2,3).numpy()


def run(log,tr,seed,n):
    start=time.process_time()
    mem=AdaptiveMemory().fit(history())
    agent=train(log)
    builder=learn(tr)
    with torch.no_grad():
        schedule=plan(log,agent.reader)
    print('schedule',schedule,flush=True)
    out={}
    training=time.process_time()-start
    for j in range(0,n,4):
        g,R,y=groups(seed+j//4,min(4,n-j),True)
        for name,a,policy in [('learned',agent,'live'),('overlap',agent,'overlap'),
                              ('schedule',Dose(agent,schedule),'schedule'),
                              ('routed',Dose(agent,schedule,builder),'schedule'),
                              ('cross',Dose(agent,schedule,builder),'cross'),
                              ('routed_overlap',Dose(agent,schedule,builder),'overlap')]:
            out.setdefault(name,[]).append(evaluate(a,mem,g,R,y,policy))
        print(j,time.process_time()-start,flush=True)
    out={k:np.concatenate(v) for k,v in out.items()}
    avg=lambda x:x.astype(float).mean((0,1,2)).round(6).tolist()
    groups_of=lambda x:x[:,:,:,1].mean((1,2))
    return dict(seed=seed,n=n,schedule=schedule,training_s=training,total_s=time.process_time()-start,
                action_practice_s=float(log['cpu_s']),graph_practice_s=float(tr['cpu_s']),
                metrics=['loss','priced','lots','mean first action (-1 stop, 0 inside, 1 outside)'],
                means={k:avg(v) for k,v in out.items()},
                first_reversal={k:float(((v[:,0,:,3]==0)&(v[:,1,:,3]==1)).mean()) for k,v in out.items()},
                priced_gain={k:paired(groups_of(v-out['routed'])) for k,v in out.items()},
                by_kind={k:v[...,0].astype(float).mean((0,1)).round(6).tolist() for k,v in out.items()},
                columns=list(out),rows=np.stack([groups_of(v) for v in out.values()],1).astype(float).round(6).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('actions')
    p.add_argument('routes')
    p.add_argument('seed',type=int)
    p.add_argument('n',type=int)
    p.add_argument('out')
    a=p.parse_args()
    o=run(np.load(a.actions),load(a.routes),a.seed,a.n)
    with open(a.out,'w') as f:
        json.dump(o,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
