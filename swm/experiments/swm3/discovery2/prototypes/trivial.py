"""Can simple statistics sort the heaps as well? Ward clustering with the TRUE number of kinds given (advantage), features that do not depend on the order of channels."""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from swm2.discovery2 import packs, sorting as Q
import itertools
D=packs.load("e18_c")
def feats(i,N,M,what):
    n=D["n"][i]; y=[D["y"][i][k,:n[k]+1,:N] for k in range(12)]; U=[D["U"][i][k,:n[k],:M] for k in range(12)]
    Y=np.concatenate(y); d=np.concatenate([np.diff(a,axis=0) for a in y]); X=np.concatenate([a[:-1] for a in y]); V=np.concatenate(U)
    st=np.sort(np.stack([Y.mean(0),Y.std(0),Y.min(0),Y.max(0),np.log(d.std(0)+1e-6),((Y-Y.mean(0))**4).mean(0)/(Y.var(0)**2+1e-9)],0),1).ravel()
    dt=[float(D["dt"][i])]; sg=np.sort(np.log(D["sig"][i][0,:N]+1e-6))
    if what=="step and noise": return np.r_[dt,sg]
    if what=="spread": return st
    A=np.concatenate([X,V,np.ones((len(X),1))],1); B=np.linalg.lstsq(A,d/D["dt"][i],rcond=None)[0]                     # linear law, order free: best match later
    if what=="linear law": return np.r_[np.sort(np.linalg.eigvals(B[:N,:N].T).real),np.sort(np.abs(np.linalg.eigvals(B[:N,:N].T).imag)),np.sort(np.linalg.svd(B[N:N+M])[1]),np.sort(np.abs(B[-1]))]
    return np.r_[feats(i,N,M,"step and noise"),st,feats(i,N,M,"linear law")]
for N,M in sorted(set(zip(D["N"].tolist(),D["M"].tolist()))):
    at=np.where((D["N"]==N)&(D["M"]==M))[0]; lab=D["family"][at]; k=len(set(lab)); r=[]
    for what in ("step and noise","spread","linear law","all"):
        F=np.stack([feats(i,N,M,what) for i in at]); F=(F-np.median(F,0))/(F.std(0)+1e-9); F=np.clip(F,-4,4)
        r.append((what,Q.agreement(fcluster(linkage(F,"ward"),k,"maxclust"),lab)))
    print((N,M),k,"kinds","dt per kind",{f:sorted(set(np.round(D["dt"][at][lab==f],3).tolist()))[:3] for f in sorted(set(lab))} if N==2 else "",r)
