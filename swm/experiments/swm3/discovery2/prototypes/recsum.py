import sys,glob,pickle,numpy as np
from swm2.discovery2.claims import boot
A={};f=[]
for p in sorted(glob.glob(f"{sys.argv[2]}/rec_{sys.argv[1]}_*.pkl")):
    a,g=pickle.load(open(p,"rb")); f+=g
    for k,v in a.items(): A.setdefault(k,[]).extend(v)
f=np.array(f); K=np.unique(f)
for k,v in A.items():
    v=np.array(v); print(f"{k:20s}",np.round(np.mean([np.nanmean(v[f==q],0) for q in K if not np.isnan(v[f==q]).all()],0),2), "gain over general",boot((np.array(A["general"])-v).mean(1)[~np.isnan(v).any(1)],f[~np.isnan(v).any(1)]))
