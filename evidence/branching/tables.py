"""Host-only. No target access during conversion of features."""
from time import process_time_ns
import numpy as np
import sklearn
from sklearn.datasets import load_iris,load_wine
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import json

def load(name,seed):
    x,y={'iris':load_iris,'wine':load_wine}[name](return_X_y=True)
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(y))
    x=x[order][:,rng.permutation(x.shape[1])]
    # 31 ordered levels, saturate beyond three pooled std dev.
    z=(x-x[:72].mean(axis=0))/np.maximum(x[:72].std(axis=0),1e-8)
    q=np.clip(np.rint(z*5)+15,0,30).astype(np.int64)
    y=rng.permutation(3)[y[order]]
    return q[:72],y[:72],q[72:],y[72:]

def rivals(x,y,q):
    opts=dict(svm=SVC(),linear=SVC(kernel='linear'),
              extra=ExtraTreesClassifier(n_estimators=128,random_state=8,n_jobs=1),
              forest=RandomForestClassifier(n_estimators=128,random_state=8,n_jobs=1),
              lda=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'),
              knn=KNeighborsClassifier(n_neighbors=3,weights='distance'),
              tree=DecisionTreeClassifier(random_state=8),
              split=DecisionTreeClassifier(max_leaf_nodes=3,random_state=8))
    for name,est in opts.items():
        start=process_time_ns()
        pred=est.fit(x,y).predict(q)
        yield name,pred,process_time_ns()-start

if __name__=='__main__':
    for name in ('iris','wine'):
        for seed in range(700,704):
            x,y,q,t=load(name,seed)
            for n in [8,16,32]:
                assert len(np.unique(y[:n]))>1
                results={k:[int((p==t).sum()),cost] for k,p,cost in rivals(x[:n],y[:n],q)}
                print(json.dumps(dict(name=name,seed=seed,cap=n,total=len(t),metrics=results,
                                      version=sklearn.__version__),separators=(',',':')),flush=True)
