import sys, time, pickle, numpy as np, torch
torch.set_num_threads(1)
from swm2.discovery2 import laws as W, packs
from scipy.cluster.hierarchy import linkage, fcluster
D=packs.load("train"); N,M=eval(sys.argv[1]); 
g,lab,at=pickle.load(open(f"{sys.argv[2]}/sleep3_{N}{M}.pkl","rb")); n=len(at)
if len(sys.argv)>3 and sys.argv[3]=="one": g=np.ones(n,int)
P={k:v[at] if isinstance(v,np.ndarray) else v for k,v in D.items()}; P["family"]=np.array([f"w{i}" for i in range(n)])
Es=[W.worlds(P,f"w{i}",None,(N,M)) for i in range(n)]; A=W.orders(N,M); t=time.time(); r=np.random.default_rng(1)
def ev(K,J): 
    e=np.full(n,-np.inf)
    for j in J: E=Es[j]; e[j]=float(torch.logsumexp(W.assign(K,E["y"][0],E["U"][0],E["sig"][0],E["live"][0],P["dt"][j],A),0))/float(E["live"][0].sum())/N
    return e
S,_=pickle.load(open(f"{sys.argv[2]}/simil16_{N}{M}.pkl","rb")); off=~np.eye(n,dtype=bool)
Z=np.where(off,S,np.nan); Z=np.clip(Z,np.nanpercentile(Z,2),None)
for _ in range(3): Z=Z-np.nanmedian(Z,0,keepdims=True); Z=Z-np.nanmedian(Z,1,keepdims=True)
Y=np.nan_to_num(Z); Y=(Y+Y.T)/2
def cross(m,J,seed):
    """evidence of worlds J under the group m, members scored by the half they are not in"""
    m=r.permutation(m); h=[m[::2],m[1::2]]; e=[]
    for f in h:
        P["family"]=np.where(np.isin(np.arange(n),f),"c","-"); e.append(ev(W.learn(P,"c",size=(N,M),R=8,h=48,rounds=8,steps=50,seed=seed)[0],J))
    x=np.logaddexp(e[0],e[1])-np.log(2); x=(e[0]+e[1])/2; x[h[0]]=e[1][h[0]]; x[h[1]]=e[0][h[1]]; return x
def ari(a,b):
    a,b=np.unique(a,return_inverse=True)[1],np.unique(b,return_inverse=True)[1]; C=np.zeros((a.max()+1,b.max()+1)); np.add.at(C,(a,b),1)
    c=lambda x:(x*(x-1)/2).sum(); e=c(C.sum(0))*c(C.sum(1))/c(np.array([len(a)])); return (c(C)-e)/((c(C.sum(0))+c(C.sum(1)))/2-e)
show=lambda m: dict(zip(*[q.tolist() for q in np.unique(lab[m],return_counts=True)]))
todo=[np.where(g==c)[0] for c in np.unique(g)]; done=[]
while todo:
    m=todo.pop()
    if len(m)<8: done.append(m); continue
    whole=cross(m,m,0)[m]; best=None
    for way in (0,1):
        if way==0: d=Y[np.ix_(m,m)]; q=d.max()-d; np.fill_diagonal(q,0); s=fcluster(linkage(q[np.triu_indices(len(m),1)],"ward"),2,"maxclust")-1
        else:                                                                        # principal direction of the profile of mutual evidence
            d=Y[np.ix_(m,m)]; d=d-d.mean(0); u=np.linalg.svd(d)[0][:,0]; s=(u>np.median(u)).astype(int)
        for it in range(4):
            if min((s==0).sum(),(s==1).sum())<4: break
            X=np.stack([cross(m[s==c],m,it+1)[m] for c in (0,1)]); new=X.argmax(0); moved=(new!=s).sum(); s=new
            if moved==0: break
        if min((s==0).sum(),(s==1).sum())>=4:
            X=np.stack([cross(m[s==c],m,9)[m] for c in (0,1)]); v=X[s,np.arange(len(m))]; diff=v-whole; z=diff.mean()/(diff.std()/np.sqrt(len(m))+1e-9)
            if best is None or diff.mean()>best[0]: best=(diff.mean(),z,s.copy(),way)
    print(show(m),"split gain",None if best is None else (round(best[0],3),round(best[1],1),best[3],show(m[best[2]==0]),show(m[best[2]==1])),round(time.time()-t),flush=True)
    if best and best[0]>0 and best[1]>2: todo+=[m[best[2]==0],m[best[2]==1]]
    else: done.append(m)
G=np.zeros(n,int)
for i,m in enumerate(done): G[m]=i
print("groups",len(done),"ARI",round(ari(G,lab),2)); pickle.dump((G,lab,at),open(f"{sys.argv[2]}/split_{N}{M}{''.join(sys.argv[3:])}.pkl","wb"))
