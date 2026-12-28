"""Can the learner tell without labels whether a world belongs to a kind it has met n times? All spaces of one size x worlds of all kinds of that size."""
import sys, pickle, numpy as np, torch
torch.set_num_threads(1)
from swm2.discovery2 import recall as C, laws as W, labs as L, grown
from swm2.discovery2.labs import rng
import glob, os
from swm2.discovery2.rec import art
S=C.load(*[os.path.basename(p) for p in sorted(glob.glob(art("L_E18.school.[0-9]*.pkl")))])
size=eval(sys.argv[1]); kinds=sorted({n for (n,l),v in S.items() if (v[0].N,v[0].M)==size}); print(size,kinds)
base=grown.Base("E4.kernel.s0"); R=[]
with grown.inside("after"):
    for own in kinds:
        f=own.split("/")[0]; got=0
        for i in L.usable("train",f,8,first=9500,limit=100)[0]:
            w,_,_=L.cached("train",f,i)
            if (w.N,w.M)!=size or got>=2: continue
            got+=1; lab,r=L.Lab(w,1e9),rng("member",0,*w.key); obs=[lab.run(L.sample_action(lab.spec,r)) for _ in range(12)]
            x=C.World(lab.spec,obs,"E4.kernel.s0",base)
            for k in (4,8):
                g=C.missed(x.general(k)[0],x.o[k:],x.o,lab.spec); eg=W.general(base,x.o,lab.spec)
                for n in kinds:
                    for l in C.LEVELS[1:]:
                        K,m,t=S[n,l]; e=C.missed(x.law((n,m),K,k,True),x.o[k:],x.o,lab.spec); s=W.fit(K,x.o,lab.spec)[0]
                        R.append((own,n,l,k,e-g,s-eg,i))
        print(own,flush=True)
pickle.dump(R,open(f"{sys.argv[2]}/member_{size[0]}{size[1]}.pkl","wb"))
for k in (4,8):
    for l in C.LEVELS[1:]:
        a=[(r[4],r[5]) for r in R if r[0]==r[1] and r[2]==l and r[3]==k]; b=[(r[4],r[5]) for r in R if r[0]!=r[1] and r[2]==l and r[3]==k]
        a,b=np.array(a),np.array(b); auc=[np.mean(a[:,None,0]<b[None,:,0]),np.mean(a[:,None,1]>b[None,:,1])]
        print("k",k,"met",l,"joins own",round(np.mean(a[:,0]<0),2),"joins foreign",round(np.mean(b[:,0]<0),2),"| by evidence: own",round(np.mean(a[:,1]>0),2),"foreign",round(np.mean(b[:,1]>0),2),"AUC later runs, evidence",np.round(auc,2))
