import sys, time, numpy as np, torch
torch.set_num_threads(1)
import hidden as Z
from swm2.discovery2 import laws as W, packs, labs as L, rec
from swm2.discovery2.labs import rng
D=packs.load("train"); KS=(1,2,4,12); arms=eval(sys.argv[2]); acc={}
for f in sys.argv[1].split(","):
    O=[]
    for i in L.usable("train",f,2,first=12000,limit=400)[0]:
        w,j,_=L.cached("train",f,i); lab,r=L.Lab(w,1e9),rng("steady exam",0,*w.key); O.append((w,j,lab,[lab.run(L.sample_action(lab.spec,r)) for _ in range(12)]))
    rows=rec.result(f"E17.exam.train.{f}")["rows"]; pick=lambda a: np.mean([[q["x"][a][z] for z in (0,1,3,5)] for q in rows],0)
    print(f"{f:10s} practised {pick('practised').round(1)} told {pick('told the kind').round(1)}",flush=True); acc.setdefault("practised",[]).append(pick("practised")); acc.setdefault("told",[]).append(pick("told the kind"))
    for a,(mod,kw) in arms.items():
        t=time.process_time(); K,h=(W if mod=="laws" else Z).learn(D,f,size=(O[0][0].N,O[0][0].M),**kw); t=time.process_time()-t; e=[]
        for w,j,lab,obs in O:
            if (w.N,w.M)!=(K.N,K.M): continue
            q=[]
            for k in KS:
                if mod=="laws": lp,b=W.fit(K,obs[:k],lab.spec); P=W.predict(K,b[0],lab.spec,j.y0,j.U,w.T_long)
                else: lp,b=Z.fit(K,obs[:k],lab.spec); P=Z.predict(K,b,lab.spec,j.y0,j.U,w.T_long)
                q.append(float(np.log(np.mean(j.errors(P)**2)+0.01)))
            e.append(q)
        e=np.mean(e,0); acc.setdefault(a,[]).append(e); print(f"   {a:12s} loss {h['loss'][-1]:5.2f} {e.round(1)} {t:.0f} s",flush=True)
[print("MEAN",a,np.mean(v,0).round(2),round(float(np.mean(v)),2)) for a,v in acc.items()]
