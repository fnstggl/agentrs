import sys, time, pickle, numpy as np, torch
torch.set_num_threads(1)
from swm2.discovery2 import laws as W, packs
from scipy.cluster.hierarchy import linkage, fcluster
D=packs.load("train"); N,M=eval(sys.argv[1]); per=16
kinds=[f for f,a,b in W.sizes(D) if (a,b)==(N,M)]
at=np.concatenate([np.where((D["family"]==f)&(D["N"]==N)&(D["M"]==M))[0][:per] for f in kinds]); lab=D["family"][at]; n=len(at)
P={k:v[at] if isinstance(v,np.ndarray) else v for k,v in D.items()}; P["family"]=np.array([f"w{i}" for i in range(n)])
Es=[W.worlds(P,f"w{i}",None,(N,M)) for i in range(n)]; A=W.orders(N,M); t=time.time()
def ev(K): return np.array([float(torch.logsumexp(W.assign(K,E["y"][0],E["U"][0],E["sig"][0],E["live"][0],P["dt"][j],A),0))/float(E["live"][0].sum())/N for j,E in enumerate(Es)])
S,lab2=pickle.load(open(f"{sys.argv[2]}/simil16_{N}{M}.pkl","rb")); off=~np.eye(n,dtype=bool)
Z=np.where(off,S,np.nan); Z=np.clip(Z,np.nanpercentile(Z,2),None)
for _ in range(3): Z=Z-np.nanmedian(Z,0,keepdims=True); Z=Z-np.nanmedian(Z,1,keepdims=True)
Y=np.nan_to_num(Z); Y=(Y+Y.T)/2; d=Y.max()-Y; np.fill_diagonal(d,0); L=linkage(d[np.triu_indices(n,1)],"average")
def ari(a,b):
    a,b=np.unique(a,return_inverse=True)[1],np.unique(b,return_inverse=True)[1]; C=np.zeros((a.max()+1,b.max()+1)); np.add.at(C,(a,b),1)
    c=lambda x:(x*(x-1)/2).sum(); e=c(C.sum(0))*c(C.sum(1))/c(np.array([len(a)])); return (c(C)-e)/((c(C.sum(0))+c(C.sum(1)))/2-e)
g=fcluster(L,n//int(sys.argv[3]),"maxclust"); r=np.random.default_rng(0)
print("start",len(np.unique(g)),"ARI",round(ari(g,lab),2))
for it in range(int(sys.argv[4])):
    U=[c for c in np.unique(g) if (g==c).sum()>=3]; X=np.full((len(U),n),-np.inf)
    for q,c in enumerate(U):
        m=r.permutation(np.where(g==c)[0]); h=[m[::2],m[1::2]]; e=[]
        for f in h:
            P["family"]=np.where(np.isin(np.arange(n),f),"c","-"); e.append(ev(W.learn(P,"c",size=(N,M),R=8,h=48,rounds=8,steps=50,seed=it)[0]))
        X[q]=(e[0]+e[1])/2; X[q][h[0]]=e[1][h[0]]; X[q][h[1]]=e[0][h[1]]
    new=np.array(U)[X.argmax(0)]; print("round",it,"groups",len(U),"->",len(np.unique(new)),"moved",int((new!=g).sum()),"ARI",round(ari(new,lab),2),"mean evidence",round(float(X.max(0).mean()),3),round(time.time()-t),flush=True); g=new
for c in np.unique(g):
    u,q=np.unique(lab[g==c],return_counts=True); print(c,dict(zip(u.tolist(),q.tolist())))
pickle.dump((g,lab,at),open(f"{sys.argv[2]}/sleep3_{N}{M}.pkl","wb"))
