import sys,time,json,numpy as np,torch
torch.set_num_threads(1)
from swm2.discovery2 import parts as P
from swm2.discovery2 import recall as C, grown, labs as L, newkinds, rec as R
from swm2.discovery2.labs import rng
mem=C.load(*[f"L_E18.school.{q}.pkl" for q in range(12)]); full={n:K for (n,l),(K,_,_) in mem.items() if l==60}
base=grown.Base("E4.kernel.s0"); KS=(1,2,4,8); split=sys.argv[2]; out=[]
for f in sys.argv[1].split(","):
    M={n:K for n,K in full.items() if n.split("/")[0]!=f}
    old={q["world"]:q["x"] for q in R.result({"dev":f"E18.dev.new.{f}","train":f"E18.dev.known.{f}"}[split])["rows"]}
    ks=R.result({"dev":f"E18.dev.new.{f}","train":f"E18.dev.known.{f}"}[split])["ks"]
    for i in list(old)[:2]:
        w,j,_=L.cached(split,f,i); lab,r=L.Lab(w,1e9),rng("steady exam",0,*w.key); v=C.World(lab.spec,[lab.run(L.sample_action(lab.spec,r)) for _ in range(max(KS))],"E4.kernel.s0",base)
        sc=lambda Y: round(float(np.log(np.mean(j.errors(np.nan_to_num(Y,nan=1e6).clip(-1e6,1e6))**2)+0.01)),2)
        for k in KS:
            t=time.process_time(); g=P.Belief({},base,v.o[:k],lab.spec); a=P.Belief(M,base,v.o[:k],lab.spec); t1=time.process_time()-t; b=P.Belief(M,base,v.o[:k],lab.spec,whole=True)
            t=time.process_time(); e=[sc(q.predict(j.y0,j.U,w.T_long)) for q in (g,a,b)]; t2=time.process_time()-t
            q=ks.index(k); o=old[i]; out.append(dict(f=f,w=i,k=k,alone=e[0],parts=e[1],whole=e[2],after=o["0|general"][q],trust=np.mean([o[f"0|trust{s}"][q] for s in range(3)]),fam=a.familiar))
            print(f"{f:10s} {i} k{k} after {out[-1]['after']:5.2f} trust {out[-1]['trust']:5.2f} | general {e[0]:5.2f} parts {e[1]:5.2f} whole {e[2]:5.2f} familiar",np.round(a.familiar,2),[ (z[0][1][0]+':'+str(z[0][1][1]) if z[0][1] else '-') for z in a.ways],f"{t1:.1f} {t2:.1f} s",flush=True)
    json.dump(out,open(sys.argv[3],"w"))
