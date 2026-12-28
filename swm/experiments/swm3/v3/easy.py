"""Does the trunk read at all, and how soon beside a plain transformer? python easy.py KIND:FAMILIES:STEPS ... (KIND plain|trunk, FAMILIES linear|all). Always 128 rows; prints training loss above even odds."""
import os
import sys, time, torch, torch.nn as nn, torch.nn.functional as F
from swm2.v3gpu import records as RD; RD.cap(8)
from swm2.v3gpu import teach as T, workspace as WS, worlds as W
import read as R
fams=dict(linear=("linear",),all=W.TRAIN)
class Plain(nn.Module):
    """rows as tokens x + y, no slots, no gates, eight blocks once; queries read the rows of the same depth"""
    def __init__(s,d=384,n=8):
        super().__init__(); s.x=nn.Sequential(nn.Linear(32,d),nn.SiLU(),nn.Linear(d,d)); s.y=nn.Embedding(4,d); s.net=nn.ModuleList(WS.Block(d,6) for _ in range(n)); s.out=nn.Linear(d,4)
    def forward(s,X,y,on,Q,classes):
        e=s.x(X[...,:4].flatten(2))+s.y(y); q=s.x(Q[...,:4].flatten(2))
        for b in s.net: q=b(q,e,on); e=b(e,None,on)
        return torch.log_softmax(s.out(WS.norm(q)).float().masked_fill(~classes[:,None],-1e9),-1)
def run(kind,fam,steps,lr=4e-4,B=128):
    torch.manual_seed(0); m=(Plain() if kind=="plain" else WS.Investigator()).cuda(); par=[p for p in m.parameters()]
    o=torch.optim.AdamW(par,lr=lr,betas=(.9,.98),weight_decay=.02,fused=True); h=[]; t=time.time()
    for s in range(steps):
        for g in o.param_groups: g["lr"]=lr*min(1,(s+1)/100)
        key,w,env,judge=T.problems(f"easy {fam} {s}",B,fams[fam],q=64)
        with torch.autocast("cuda",torch.bfloat16):
            if kind=="plain":
                X,y,on=env.rows(torch.full((B,),128,device="cuda")); p=m(X,y,on,judge.X,env.classes)
            else:
                out,_=R.stages(m,env,key,[128],m.rows(judge.X)); p=out[-1].direct
        l=-p.gather(2,judge.y[...,None]).mean(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_([q for q in par if q.grad is not None],1.); o.step(); h.append((l-torch.log(env.k.float()).mean()).detach())
        if s%100==99: print(kind,fam,s+1,"above even odds",round(float(torch.stack(h[-50:]).mean()),4),round(time.time()-t),"s",flush=True)
for a in sys.argv[1:]:
    k,f,n=a.split(":"); run(k,f,int(n))
