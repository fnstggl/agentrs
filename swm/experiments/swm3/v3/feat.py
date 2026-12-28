"""Descent through the solve on the rows of ONE problem: each graph's inner weights lower the leave-one-out loss of its own 128 rows. python feat.py ROWS. (Overfits at once; kept as a negative.)"""
import sys,time,torch
from swm2.v3gpu import records as RD; RD.cap(6.5)
from swm2.v3gpu import graph as G, keyed as KE, learn as LE, rivals as RV, teach as T, worlds as W, solve as SO, pooled as PO
from read import Library
L=Library("cho1"); g0=L.graphs.pick(torch.arange(64,device="cuda")); m=64; n=int(sys.argv[1]); P=12; E=2
class Own(PO.Shared):
    def __init__(s,g,key,prob,E):
        super().__init__(g,key,E,at=1); dev=g.op.device
        s.prob=prob; s.plan=G.Plan(g.pick(torch.arange(len(g),device=dev).repeat_interleave(E)),prob.repeat_interleave(E),int(prob.max())+1,check=False)
def go(fams,lr,wd,looks=(0,15,30,60,120)):
    out={}
    for b in range(2):
        key,w,env,_=T.problems(f"feat {b}",P,fams,most=max(n,128)); J=W.Judge(w,256); X,y,on=env.rows(torch.full((P,),n,device="cuda"))
        pr=torch.arange(P,device="cuda").repeat_interleave(m); g=g0.pick(torch.arange(m,device="cuda").repeat(P)); s=Own(g,KE.sub(key,m),pr,E); W0={k:v.clone() for k,v in s.W.items()}
        mm={k:torch.zeros_like(v) for k,v in s.W.items()}; vv={k:torch.zeros_like(v) for k,v in s.W.items()}; t=time.time()
        for u in range(looks[-1]+1):
            if u in looks:
                o,a=s.answer(X,y,on,env.classes,J.X); o=o[:,0].gather(2,y[pr][...,None])[...,0]; a=a[:,0].gather(2,J.y[pr][...,None])[...,0]
                sc=o.mean(1).view(P,m); A=a.view(P,m,-1); mix=-torch.logsumexp(torch.log_softmax(SO.SURE*n*sc,1)[...,None]+A,1).mean(1); one=-A.mean(2)
                out.setdefault(u,[]).append((mix,one.mean(1),one.gather(1,sc.argmax(1)[:,None])[:,0],one.min(1).values,-sc.mean(1)))
            if u==looks[-1]: break
            _,D=s.gradient(X,y,on,env.classes); nr=sum(v.flatten(1).square().sum(1).view(-1,E).sum(1) for v in D.values()).sqrt(); c=(1/nr.clamp(min=1e-9)).clamp(max=1).repeat_interleave(E)
            for k,x in D.items():
                x=x*c.view(-1,*(1,)*(x.dim()-1)); mm[k]=.9*mm[k]+.1*x; vv[k]=.99*vv[k]+.01*x*x
                s.W[k]=s.W[k]-lr*((mm[k]/(1-.9**(u+1)))/((vv[k]/(1-.99**(u+1))).sqrt()+1e-8)+wd*(s.W[k]-W0[k]))
        sec=time.time()-t
    return {u:[round(float(torch.cat([x[i] for x in v]).mean()),3) for i in range(5)] for u,v in out.items()},round(sec,1)
print("rows",n,"| after updates: mixture, mean graph, chosen by score, best, own score",flush=True)
for part,f in (("known",W.TRAIN),("new",W.DEVELOP)):
    for lr,wd in ((.01,0.),(.03,0.),(.01,1.)): print(part,lr,wd,*go(f,lr,wd),flush=True)
