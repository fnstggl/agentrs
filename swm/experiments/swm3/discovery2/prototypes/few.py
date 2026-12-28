import sys, time, numpy as np, torch
torch.set_num_threads(1)
from swm2.discovery2 import laws as W, packs, labs as L, rec
from swm2.discovery2.labs import rng
D=packs.load("train"); KS=(1,2,4,12)
kw=eval(sys.argv[2]); ns=eval(sys.argv[3]); acc={n:[] for n in ns}; gen=[]
for f in sys.argv[1].split(","):
    O=[]
    for i in L.usable("train",f,2,first=12000,limit=400)[0]:
        w,j,_=L.cached("train",f,i); lab,r=L.Lab(w,1e9),rng("steady exam",0,*w.key); O.append((w,j,lab,[lab.run(L.sample_action(lab.spec,r)) for _ in range(12)]))
    rows=rec.result(f"E17.exam.train.{f}")["rows"]; g=np.mean([[q["x"]["practised"][z] for z in (0,1,3,5)] for q in rows],0); gen.append(g); line=[]
    for n in ns:
        e=[]
        for w,j,lab,obs in O:
            try: K,h=W.learn(D,f,first=n,size=(w.N,w.M),**kw)
            except Exception as x: print(f,n,repr(x)[:80]); continue
            q=[]
            for k in KS:
                lp,b=W.fit(K,obs[:k],lab.spec); q.append(float(np.log(np.mean(j.errors(W.predict(K,b[0],lab.spec,j.y0,j.U,w.T_long,W.Rest(K,b[0],obs[:k],lab.spec)))**2)+0.01)))
            e.append(q)
        acc[n].append(np.mean(e,0)); line.append(f"{n}: {np.mean(e,0).round(1)}")
    print(f"{f:10s} general {g.round(1)}",*line,flush=True)
print("MEAN general",np.mean(gen,0).round(2),{n:np.mean(v,0).round(2).tolist() for n,v in acc.items()})
