import sys, time, numpy as np, torch
torch.set_num_threads(1)
from swm2.discovery2 import laws as W, terms as Z, packs, labs as L, rec
from swm2.discovery2.labs import rng
D=packs.load("train"); KS=(1,2,4,12)
arms=eval(sys.argv[2]); ns=eval(sys.argv[3]); acc={}; gen=[]
for f in sys.argv[1].split(","):
    O=[]
    for i in L.usable("train",f,2,first=12000,limit=400)[0]:
        w,j,_=L.cached("train",f,i); lab,r=L.Lab(w,1e9),rng("steady exam",0,*w.key); O.append((w,j,lab,[lab.run(L.sample_action(lab.spec,r)) for _ in range(12)]))
    rows=rec.result(f"E17.exam.train.{f}")["rows"]; g=np.mean([[q["x"]["practised"][z] for z in (0,1,3,5)] for q in rows],0); gen.append(g); print(f"{f:10s} general {g.round(1)}",flush=True)
    for n in ns:
        for a,(mod,kw) in arms.items():
            t=time.process_time(); K,h=(W if mod=="laws" else Z).learn(D,f,first=n,size=(O[0][0].N,O[0][0].M),**kw); t=time.process_time()-t; e=[]
            for w,j,lab,obs in O:
                if (w.N,w.M)!=(K.N,K.M): continue
                q=[]
                for k in KS:
                    lp,b=W.fit(K,obs[:k],lab.spec); q.append([float(np.log(np.mean(j.errors(W.predict(K,b[0],lab.spec,j.y0,j.U,w.T_long,x))**2)+0.01)) for x in (None,W.Rest(K,b[0],obs[:k],lab.spec))])
                e.append(q)
            e=np.mean(e,0); acc.setdefault((n,a),[]).append(e); print(f"   met {n:2d} {a:10s} loss {h['loss'][-1]:5.2f} {e[:,0].round(1)} with rest {e[:,1].round(1)} {t:.0f} s",flush=True)
print("MEAN general",np.mean(gen,0).round(2)); [print(n,a,np.mean(v,0)[:,1].round(2), "mean", round(np.mean(v,0)[:,1].mean(),2)) for (n,a),v in acc.items()]
