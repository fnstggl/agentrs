from explore import *
print('rank on probe pool',Counter(np.linalg.matrix_rank(D[r].astype(float)) for r in v if len(r)>1))
for r in v:
 if len(r)>25:
    print(len(r),np.linalg.matrix_rank(D[r].astype(float)),len(np.unique(D[r].T,axis=0)),len(np.unique(G[r].reshape(len(r),8),axis=0)))
