"""Learn when to rewrite an operator, split a readout, or discard features."""
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from panels import P, KINDS
from summarize import paired

STEPS=[0,1,3,6]


class Selector(nn.Module):
    def __init__(self,x):
        super().__init__()
        self.register_buffer('mu',x.mean((0,1)))
        self.register_buffer('sd',x.std((0,1)).clamp_min(.1))
        self.gru=nn.GRU(x.size(-1),48,batch_first=True)
        self.read=nn.Sequential(nn.Linear(48+x.size(-1),32),nn.SiLU(),nn.Linear(32,P.N))

    def forward(self,x,h=None):
        v=((x-self.mu)/self.sd).clamp(-5,5)
        z,h=self.gru(v,h)
        return self.read(torch.cat((v,z),2)),h


def train(data,seed=53,steps=360):
    # Paired counterfactual costs after a fresh fit on real purchased labels.
    # Fit a residual relative to the mean of the available deployments so a
    # learner cannot reduce error just by predicting how hard the group is.
    x=torch.tensor(data['64_features'])
    l=torch.tensor(data['64_losses']).mean(-1)
    torch.manual_seed(seed)
    net=Selector(x)
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    for step in range(steps):
        i=torch.randint(len(x),(96,))
        z=net(x[i])[0][:,STEPS]
        t=l[i]
        d=t-t.mean(-1,keepdim=True)
        cost=nn.functional.smooth_l1_loss(z,-d*10,beta=.4)+.5*((z*3).softmax(-1)*d).sum(-1).mean()
        opt.zero_grad()
        cost.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
    return net.eval()


def frozen(data):
    # No purchased answers inform the structure. Only fit layers on purchased labels.
    L=data['64_losses'].mean(-1).mean(0)
    blind=np.array([0,3,4])
    return blind[L[:,blind].argmin(1)]


def panel(data,net,blind):
    l=data['64_losses'].mean(-1)
    x=torch.tensor(data['64_features'])
    with torch.no_grad():
        score=net(x)[0][:,STEPS].numpy()
    c=score.argmax(-1)
    pick=lambda z:np.take_along_axis(l,z[...,None],axis=2)[...,0]
    ix=np.arange(len(x)).reshape(-1,5)[:,[3,2,1,4,0]].reshape(-1)
    out={k:l[:,:,i] for i,k in enumerate(P.MODES)}
    out['prior']=pick(np.broadcast_to(blind,c.shape))
    out['selector']=pick(c)
    out['cross_gate']=pick(c[ix])
    out['loo']=pick(x.numpy()[:,STEPS,11:16].argmax(-1))
    for mem in ['base','0','64']:
        for j,k in enumerate(('map','pool','likelihood')):
            out[mem+'_'+k]=np.take_along_axis(data[mem+'_losses'].mean(-1),data[mem+'_choices'][:,STEPS,j:j+1],2)[...,0]
    means=lambda v:np.round(v.mean(0),6).tolist()
    groups=lambda v:v[:,-1].reshape(-1,5)
    diff={k:paired(groups(v-out['selector']).mean(1)) for k,v in out.items() if k!='selector'}
    diff.update({k+' minus 64_map':paired(groups(out[k]-out['64_map']).mean(1)) for k in ('base_map','0_map')})
    diff['readout_keep_minus_split']=paired(groups(out['keep']-out['split'])[:,3])
    diff['change_split_minus_edit']=paired(groups(out['split']-out['edit'])[:,1:3].mean(1))
    return dict(seed=int(data['seed']),cpu_s=float(data['cpu_s']),curves={k:means(v) for k,v in out.items()},
                by_kind={k:means(groups(v)) for k,v in out.items()},difference_from_selector_or_named=diff,
                frequency=np.round(np.eye(P.N)[c[:,-1]].reshape(-1,5,P.N).mean(0),4).tolist(),
                columns=list(out),rows_by_group=np.stack([groups(v).mean(1) for v in out.values()],1).round(6).tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('practice')
    parser.add_argument('familiar')
    parser.add_argument('novel')
    a=parser.parse_args()
    practice=np.load(a.practice)
    t=time.process_time()
    net=train(practice)
    report=dict(rows=[8,12,20,32],kinds=KINDS,choices=P.MODES,practice_groups=len(practice['64_features'])//5,
                practice_s=float(practice['cpu_s']),training_s=time.process_time()-t)
    for name in ['familiar','novel']:
        report[name]=panel(np.load(getattr(a,name)),net,frozen(practice))
    print(json.dumps(report,separators=(',',':'),allow_nan=False))
