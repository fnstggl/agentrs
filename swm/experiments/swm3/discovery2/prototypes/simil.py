import sys, time, pickle, numpy as np, torch
torch.set_num_threads(1)
from swm2.discovery2 import laws as W, packs
D=packs.load("train"); N,M=eval(sys.argv[1]); per=int(sys.argv[2])
kinds=[f for f,a,b in W.sizes(D) if (a,b)==(N,M)]
at=np.concatenate([np.where((D["family"]==f)&(D["N"]==N)&(D["M"]==M))[0][:per] for f in kinds]); lab=D["family"][at]
P={k:v[at] if isinstance(v,np.ndarray) else v for k,v in D.items()}; P["family"]=np.array([f"w{i}" for i in range(len(at))])
Es=[W.worlds(P,f"w{i}",None,(N,M)) for i in range(len(at))]; A=W.orders(N,M); t=time.time(); S=np.zeros((len(at),len(at)))
for i in range(len(at)):
    K,_=W.learn(P,f"w{i}",size=(N,M),R=6,h=48,rounds=4,steps=60)
    for j,E in enumerate(Es):
        s=W.assign(K,E["y"][0],E["U"][0],E["sig"][0],E["live"][0],P["dt"][j],A); S[i,j]=float(torch.logsumexp(s,0))/float(E["live"][0].sum())/N
    if i%10==0: print(i,round(time.time()-t),flush=True)
pickle.dump((S,lab),open(f"{sys.argv[3]}/simil_{N}{M}.pkl","wb"))
off=~np.eye(len(at),dtype=bool); same=(lab[:,None]==lab[None])&off
auc=lambda Z: float(np.mean(Z[same][:,None]>Z[off&~same][None,::7]))
def centre(S):
    Z=np.where(off,S,np.nan); Z=np.clip(Z,np.nanpercentile(Z,2),None)
    for _ in range(3): Z=Z-np.nanmedian(Z,0,keepdims=True); Z=Z-np.nanmedian(Z,1,keepdims=True)
    return np.nan_to_num(Z)
Z=centre(S); Y=(Z+Z.T)/2
print("AUC raw",auc(np.where(off,S,0)),"centred",auc(Z),"both ways",auc(Y))
near=np.argsort(-np.where(off,Y,-1e9),1)[:,0]; print("nearest neighbour is of the same kind",np.mean(lab[near]==lab),"chance",1/len(kinds)); print({f:round(float(np.mean(lab[near][lab==f]==f)),2) for f in kinds})
