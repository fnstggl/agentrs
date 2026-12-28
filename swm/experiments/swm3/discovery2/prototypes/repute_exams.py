import sys,pickle,numpy as np,torch; torch.set_num_threads(1)
import repute as Q
from swm2.discovery2 import arrangements as A, encounters, rec as R, newkinds, newerkinds, grown, labs as L, recall as C, parts as P
from swm2.discovery2.fields import rounding
from swm2.discovery2.rec import rng, art
A.alphabets(); mix=[f"L_E21.dev.{q}.pkl" for q in range(5)]
U=R.read_json(encounters.DRAWN)["kinds"]; u=sorted(U); u=[u[i] for i in rng("e22 dev").permutation(len(u))]
fame=pickle.load(open(art("proto_rep2.pkl"),"rb"))["fame"] if 0 else {}; allm=A.spaces([*mix,*A.SCHOOL]); base=grown.Base(A.NET); rows=[]
todo=[x for q in range(20) for x in ((f"mix{140+q}","mix"),(u[q],U[u[q]]))]
with grown.inside("after"), rounding():
    for f,sp in todo:
        mem={q:v[0] for q,v in allm.items() if q.split("/")[0]!=f}
        for i in L.usable(sp,f,1,first=778000,limit=400)[0]:
            w,j,_=L.cached(sp,f,i); lab,r=L.Lab(w,1e9),rng("arrangements exam",0,*w.key)
            v=C.World(lab.spec,[lab.run(L.sample_action(lab.spec,r)) for _ in range(12)],A.NET,base); ask=(j.y0,j.U,w.T_long)
            for k in A.KS:
                B=P.Belief(mem,base,v.o[:k],lab.spec); G=Q.answers(B,*ask); l=Q.leads(B)
                sc=np.sqrt(np.maximum(j.scale,1e-12)) if hasattr(j,"scale") else None
                rows.append({"env":"mix" if f.startswith("mix") else "unlike","kind":f,"k":k,"steps":sum(o["T"] for o in v.o[:k]),"leads":l,"scale":Q.scale(v.o[:k]),"lo":np.min([o["y"].min(0) for o in v.o[:k]],0),"hi":np.max([o["y"].max(0) for o in v.o[:k]],0),"G":G.astype(np.float32),"E":np.stack([j.errors(g)-0 for g in G]).astype(np.float32),"judge":(j.y0,j.U,j.truth),"own":Q.unseen(mem,base,v.o[:k],lab.spec)})
        pickle.dump(rows,open(sys.argv[1],"wb"))
    print(len(rows))
