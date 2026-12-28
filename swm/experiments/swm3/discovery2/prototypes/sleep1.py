import sys, time, pickle, numpy as np, torch
torch.set_num_threads(1)
from swm2.discovery2 import laws as W, packs, grown
from scipy.cluster.hierarchy import linkage, fcluster
D=packs.load("train"); N,M=eval(sys.argv[1]); per=int(sys.argv[2])
kinds=[f for f,a,b in W.sizes(D) if (a,b)==(N,M)]
at=np.concatenate([np.where((D["family"]==f)&(D["N"]==N)&(D["M"]==M))[0][:per] for f in kinds]); lab=D["family"][at]; n=len(at)
P={k:v[at] if isinstance(v,np.ndarray) else v for k,v in D.items()}; P["family"]=np.array([f"w{i}" for i in range(n)])
Es=[W.worlds(P,f"w{i}",None,(N,M)) for i in range(n)]; A=W.orders(N,M); t=time.time()
def ev(K): return np.array([float(torch.logsumexp(W.assign(K,E["y"][0],E["U"][0],E["sig"][0],E["live"][0],P["dt"][j],A),0))/float(E["live"][0].sum())/N for j,E in enumerate(Es)])
S=np.stack([ev(W.learn(P,f"w{i}",size=(N,M),R=6,h=48,rounds=4,steps=60)[0]) for i in range(n)]); print("laws",round(time.time()-t),flush=True)
pickle.dump((S,lab),open(f"{sys.argv[3]}/simil16_{N}{M}.pkl","wb"))
off=~np.eye(n,dtype=bool)
def centre(S):
    Z=np.where(off,S,np.nan); Z=np.clip(Z,np.nanpercentile(Z,2),None)
    for _ in range(3): Z=Z-np.nanmedian(Z,0,keepdims=True); Z=Z-np.nanmedian(Z,1,keepdims=True)
    return np.nan_to_num(Z)
def ari(a,b):
    a,b=np.unique(a,return_inverse=True)[1],np.unique(b,return_inverse=True)[1]; C=np.zeros((a.max()+1,b.max()+1)); np.add.at(C,(a,b),1)
    c=lambda x:(x*(x-1)/2).sum(); e=c(C.sum(0))*c(C.sum(1))/c(np.array([len(a)])); return (c(C)-e)/((c(C.sum(0))+c(C.sum(1)))/2-e)
Y=centre(S); Y=(Y+Y.T)/2; d=Y.max()-Y; np.fill_diagonal(d,0); L=linkage(d[np.triu_indices(n,1)],"average")
for k in (6,9,12,18,27,40): print("clusters",k,"ARI",round(ari(fcluster(L,k,"maxclust"),lab),2))
k=int(sys.argv[4]) if len(sys.argv)>4 else 2*len(kinds); g=fcluster(L,k,"maxclust")
for it in range(4):
    g=np.unique(g,return_inverse=True)[1]; Q={}; 
    for c in range(g.max()+1):
        if (g==c).sum()<2: continue
        P["family"]=np.where(g==c,"c","-"); K,h=W.learn(P,"c",size=(N,M),R=8,h=48,rounds=10,steps=60); Q[c]=ev(K)
    C=np.array(sorted(Q)); X=np.stack([Q[c] for c in C]); 
    new=C[X.argmax(0)]; print("round",it,"clusters",len(C),"ARI",round(ari(g,lab),2),"->",round(ari(new,lab),2),"moved",int((new!=g).sum()),round(time.time()-t),flush=True)
    # merge clusters whose members are explained by another space nearly as well as by their own
    own=np.array([X[a][new==c].mean() if (new==c).any() else -9 for a,c in enumerate(C)]); 
    for a in np.argsort([(new==c).sum() for c in C]):
        m=new==C[a]
        if not m.any(): continue
        z=[X[b][m].mean() if b!=a and (new==C[b]).sum()>=m.sum() else -np.inf for b in range(len(C))]; b=int(np.argmax(z))
        if z[b]>own[a]-0.15: new[m]=C[b]
    g=new; print("   after joining", len(np.unique(g)), "ARI", round(ari(g,lab),2))
for c in np.unique(g):
    u,q=np.unique(lab[g==c],return_counts=True); print(c,dict(zip(u.tolist(),q.tolist())))
