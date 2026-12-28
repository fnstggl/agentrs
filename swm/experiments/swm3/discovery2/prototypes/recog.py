import sys, time, collections, numpy as np, torch
torch.set_num_threads(1)
from swm2.discovery2 import laws as W, labs as L, rec as R
from swm2.discovery2.labs import rng
from swm2.discovery2.claims import boot
mode,q,n,tags=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4].split(",")
kinds={}
for t in tags: kinds.update(W.load(t))
M=W.Memory(kinds,"E4.kernel.s0")
KS=(1,2,3,4,6,12) if mode=="train" else (2,3,4,6,8,12)
F=(L.families("train") if mode=="train" else L.families("dev")+tuple(f for f in ("longecho","switchyard","tripwire")))[q::n]
A=collections.defaultdict(list); fam=[]; t0=time.time()
for f in F:
    sp="train" if mode=="train" else L.REG[f]["split"]
    old=R.result(f"E17.exam.train.{f}")["rows"] if mode=="train" else R.result(f"E13.exam.main.{f}")["rows"][:3]
    for row in old:
        w,j,_=L.cached(sp,f,row["world"]); lab,r=L.Lab(w,1e9),rng("steady exam",0,*w.key)
        obs=[lab.run(L.sample_action(lab.spec,r)) for _ in range(12)]
        sc=lambda Y: float(np.log(np.mean(j.errors(Y)**2)+0.01))
        own=f"{f}/{w.N}{w.M}"; g=row["x"]["practised" if mode=="train" else "present"]; e=collections.defaultdict(list); names=[]
        for i,k in enumerate(KS):
            C=M.recognise(obs[:k],lab.spec); s,nm,b=C[0]
            P=lambda nm,b,rest: sc(W.predict(kinds[nm],b,lab.spec,j.y0,j.U,w.T_long,W.Rest(kinds[nm],b,obs[:k],lab.spec) if rest else None))
            e["general"].append(g[i])
            z=[c for c in C if c[1]==own]
            if z: e["right kind"].append(P(own,z[0][2],0)); e["right kind + rest"].append(P(own,z[0][2],1))
            else: e["right kind"].append(np.nan); e["right kind + rest"].append(np.nan)
            e["recognised"].append(g[i] if nm is None else P(nm,b,0)); e["recognised + rest"].append(g[i] if nm is None else P(nm,b,1))
            gl=[c[0] for c in C if c[1] is None][0]
            names.append((nm or "general").split("/")[0]+f"{s-gl:+.0f}")
        for a,v in e.items(): A[a].append(v)
        fam.append(f); print(f,row["world"],names,"gen",np.round(e["general"],1),"right+rest",np.round(e["right kind + rest"],1),"rec+rest",np.round(e["recognised + rest"],1),round(time.time()-t0),flush=True)
import pickle; pickle.dump((dict(A),fam),open(f"{sys.argv[5]}/rec_{mode}_{q}.pkl","wb"))
