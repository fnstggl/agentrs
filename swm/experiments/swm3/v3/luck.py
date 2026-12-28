"""How much of a child's outcome is its graph and how much is luck? One recorded pool of 96 children a problem (field.py) is trained again with other starting weights. python luck.py"""
import sys,time,torch
from swm2.v3gpu import records as RD; RD.cap(5)
from swm2.v3gpu import graph as G, keyed as KE, lab as LAB, teach as T, worlds as W
from evidence import pair
FI=("op","a","b","c","slot","rounds","nv","ns"); P=32
for part,f in (("known",W.TRAIN),("new",W.DEVELOP)):
    d=RD.load(f"v3_field_fie1_{part}_0"); key,w,env,_=T.problems(f"field judged {part} 0",P,f,most=2048); J=W.Judge(w,512); plan=LAB.Plan(updates=150,batch=128,purse=1e9)
    N=LAB.Notes(env,2048,key,plan); assert torch.equal(N.yh[:,:256].cpu().to(torch.int8),d["y"])
    j=torch.arange(64,160); g=G.Graphs(**{k:d[k][:,j].flatten(0,1).long().cuda() for k in FI}); none=torch.full((P,96),-1,device="cuda")
    LAB.attempt(N,g,none,none*0,999,J)
    a,b,h1,h2=d["loss"][:,j].cuda(),N.loss,d["held"][:,j].cuda(),N.held
    rk=lambda v:v.argsort(1).argsort(1).float(); cor=lambda u,v:float(torch.stack([torch.corrcoef(torch.stack([p,q]))[0,1] for p,q in zip(rk(u),rk(v))]).mean())
    st=d["loss"][:,:64].cuda().gather(1,d["held"][:,:64].cuda().argmax(1)[:,None])[:,0]
    top=lambda s,l,m:l.gather(1,s.topk(m,1).indices).min(1).values
    u=KE.uniform(KE.keys("x",P),"u",96)
    print(part,"rank of one training against another",round(cor(a,b),3),"held against private, same training",round(cor(-h1,a),3),"| start",round(float(st.mean()),4),"mean child",round(float(b.mean()),4),"best 24 of the other training, their best now",round(float(top(-a,b,24).mean()),4),"24 by chance, their best",round(float(top(u,b,24).mean()),4),"all 96, best",round(float(b.min(1).values.mean()),4),
          "| gain of 24 picked by the other training over chance",pair(top(u,b,24),top(-a,b,24)),flush=True)
    s2=lambda x,y:float(((x-y)**2).mean().div(2).sqrt()); print("   noise of one training",round(s2(a.clamp(max=2),b.clamp(max=2)),4),"spread within a pool",round(float(a.clamp(max=2).std(1).mean()),4))
