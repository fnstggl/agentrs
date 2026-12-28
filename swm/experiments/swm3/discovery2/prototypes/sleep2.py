import sys, time, pickle, numpy as np, torch
torch.set_num_threads(1)
from swm2.discovery2 import laws as W, packs, grown
D=packs.load("train"); N,M=eval(sys.argv[1]); per=16
kinds=[f for f,a,b in W.sizes(D) if (a,b)==(N,M)]
at=np.concatenate([np.where((D["family"]==f)&(D["N"]==N)&(D["M"]==M))[0][:per] for f in kinds]); lab=D["family"][at]; n=len(at)
P={k:v[at] if isinstance(v,np.ndarray) else v for k,v in D.items()}; P["family"]=np.array([f"w{i}" for i in range(n)])
Es=[W.worlds(P,f"w{i}",None,(N,M)) for i in range(n)]; A=W.orders(N,M); t=time.time()
def ev(K): return np.array([float(torch.logsumexp(W.assign(K,E["y"][0],E["U"][0],E["sig"][0],E["live"][0],P["dt"][j],A),0))/float(E["live"][0].sum())/N for j,E in enumerate(Es)])
S,lab2=pickle.load(open(f"{sys.argv[2]}/simil16_{N}{M}.pkl","rb")); assert (lab2==lab).all()
off=~np.eye(n,dtype=bool)
def centre(S,mask):
    Z=np.where(mask,S,np.nan); Z=np.clip(Z,np.nanpercentile(Z,2),None)
    for _ in range(3): Z=Z-np.nanmedian(Z,0,keepdims=True); Z=Z-np.nanmedian(Z,1,keepdims=True)
    return np.nan_to_num(Z,nan=0)
Y=centre(S,off); Y=(Y+Y.T)/2; Y[~off]=-9
# general belief
base=grown.Base("E4.kernel.s0"); G=np.zeros(n)
for j,E in enumerate(Es):
    T=[int(q) for q in E["live"][0].sum(1)]
    obs=[dict(y=E["y"][0][k,:T[k]+1].numpy().astype(float),U=E["U"][0][k,:T[k]].numpy().astype(float),T=T[k],sigma=E["sig"][0].numpy().astype(float)) for k in range(len(T))]
    G[j]=W.general(base,obs,dict(N=N,M=M,dt=float(P["dt"][j]),size=np.ones(N)))/sum(T)/N
print("general",round(time.time()-t),flush=True)
near=np.argsort(-Y,1)
nuc=[]
for j in range(n):
    c=[j]+list(near[j,:2]); nuc.append((np.mean([Y[a,b] for a in c for b in c if a!=b]),tuple(sorted(c))))
nuc=sorted(set(nuc),reverse=True); used=np.zeros(n,int); start=[]
for s,c in nuc:
    if sum(used[list(c)]>=1)<=1: start.append(c); used[list(c)]+=1
print(len(start),"nuclei; pure",np.mean([len(set(lab[list(c)]))==1 for c in start]).round(2),"kinds touched purely",len({lab[c[0]] for c in start if len(set(lab[list(c)]))==1}),flush=True)
out=[]
def f1(c):
    b=(0,"")
    for f in kinds:
        k=lab==f; h=np.isin(np.arange(n),list(c)); q=2*(k&h).sum()/(k.sum()+h.sum()); b=max(b,(q,f))
    return round(float(b[0]),2),b[1]
X=[]; C=[]
for c in start:
    c=list(c); tr=[]
    for it in range(4):
        P["family"]=np.where(np.isin(np.arange(n),c),"c","-"); K,h=W.learn(P,"c",size=(N,M),R=8,h=48,rounds=6 if it<3 else 10,steps=50); e=ev(K)
        gain=e-G; new=np.where(gain>0)[0]; tr.append((len(c),f1(c)[0],len(new)))
        if it==3: break
        # members and those explained better than by the general belief, at most doubling
        rank=[j for j in np.argsort(-gain) if gain[j]>0][: 2*len(c)]; c=sorted(set(rank)) if len(rank)>=3 else c
    X.append(gain); C.append(c); print(f1(c),tr,round(time.time()-t),flush=True)
pickle.dump((X,C,lab,G),open(f"{sys.argv[2]}/sleep2_{N}{M}.pkl","wb"))
best={f:max([f1(c)[0] for c in C if f1(c)[1]==f] or [0]) for f in kinds}; print("best F1 per kind",best)
