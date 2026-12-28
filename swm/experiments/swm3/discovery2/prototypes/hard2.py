import sys, time, numpy as np, torch
torch.set_num_threads(1)
from swm2.discovery2 import study as Y, laws as W, packs, labs as L, rec
from swm2.discovery2.labs import rng
f=sys.argv[1]; per=int(sys.argv[2])
ep=[packs.episode("dev",f,i,"d2") for i in L.usable("dev",f,per,"d2",20000,limit=12*per+20)[0]]
D={k:np.stack([e[k] for e in ep]) for k in ("y","U","n","sig")}; D.update({k:np.array([e[k] for e in ep]) for k in ("N","M","dt","family")})
old=rec.result(f"E18.dev.new.{f}"); O=[]
for i in L.usable("dev",f,3,first=7000,limit=400)[0]:
    w,j,_=L.cached("dev",f,i); lab,r=L.Lab(w,1e9),rng("steady exam",0,*w.key); O.append((w,j,lab,[lab.run(L.sample_action(lab.spec,r)) for _ in range(12)]))
print(f,"general",np.mean([q["x"]["0|general"] for q in old["rows"]],0)[[0,1,3,6]].round(2),flush=True)
for name,n,kw in eval(sys.argv[3]):
    t=time.process_time(); K,h=(Y if kw.pop('study',0) else W).learn(D,f,first=n,**kw); t=time.process_time()-t; e=[]
    for w,j,lab,obs in O:
        q=[]
        for k in (1,2,4,12):
            lp,b=W.fit(K,obs[:k],lab.spec); q.append([float(np.log(np.mean(j.errors(W.predict(K,b[0],lab.spec,j.y0,j.U,w.T_long,x))**2)+0.01)) for x in (None,W.Rest(K,b[0],obs[:k],lab.spec))])
        e.append(q)
    e=np.mean(e,0); print(h.get('held'),h.get('best')); print(f"  {name:28s} loss {h['loss'][-1]:5.2f} alone {e[:,0].round(1)} rest {e[:,1].round(1)} {t:.0f} s",flush=True)
