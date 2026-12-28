import sys, time, json, numpy as np, torch
torch.set_num_threads(1)
import hidden as Z
from swm2.discovery2 import laws as W, packs, labs as L, newkinds
from swm2.discovery2.labs import rng
D=packs.load("e18_dev"); KS=(1,2,3,4,6,8,12); out=[]
for f in sys.argv[1].split(","):
    O=[]
    for i in L.usable("dev",f,5,first=7000,limit=400)[0]:
        w,j,_=L.cached("dev",f,i); lab,r=L.Lab(w,1e9),rng("steady exam",0,*w.key); O.append((i,w,j,lab,[lab.run(L.sample_action(lab.spec,r)) for _ in range(12)]))
    size=(O[0][1].N,O[0][1].M); row={}
    for s in (0,1):
        for a,mod,kw in (("fixed",W,dict(R=12,h=64,rounds=14,steps=100)),("learned",Z,dict())):
            t=time.process_time(); K,h=mod.learn(D,f,size=size,seed=s,**kw); t=time.process_time()-t
            for i,w,j,lab,obs in O:
                if (w.N,w.M)!=size: continue
                for k in KS:
                    lp,b=mod.fit(K,obs[:k],lab.spec); P=(W.predict(K,b[0],lab.spec,j.y0,j.U,w.T_long) if mod is W else Z.predict(K,b,lab.spec,j.y0,j.U,w.T_long)); P=np.nan_to_num(P,nan=1e6).clip(-1e6,1e6)
                    out.append(dict(f=f,w=i,s=s,a=a,k=k,lp=float(lp),e=float(np.log(np.mean(j.errors(P)**2)+0.01)),loss=h["loss"][-1],t=t))
    q=lambda a,s: np.mean([[r["e"] for r in out if r["f"]==f and r["a"]==a and r["s"]==s and r["k"]==k] for k in KS])
    print(f"{f:11s} {size} fixed {q('fixed',0):5.2f} {q('fixed',1):5.2f}  learned {q('learned',0):5.2f} {q('learned',1):5.2f}  loss",{a:round(np.mean([r['loss'] for r in out if r['f']==f and r['a']==a]),2) for a in ('fixed','learned')},"s",round(t),flush=True)
    json.dump(out,open(sys.argv[2],"w"))
