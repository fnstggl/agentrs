import numpy as np
import itertools as it
import json
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import pdist
from sklearn.datasets import load_sample_images
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifier
from camera import table

def rules(z):
    vals=[a>b for a,b in it.combinations(z.T,2)]
    a,b,c,d=z.T
    for u,v,w in [(b,c,d),(c,b,d),(d,b,c)]:
        vals.append(abs(a-u)>abs(v-w))
    return np.array(vals,dtype=int)

def banks(x):
    atomic=np.array([a>15 for a in x.T],int)
    pairs=np.array([a>b for a,b in it.combinations(x.T,2)],int)
    # Mean of raw groups is an informed conventional procedure.
    tree=linkage(pdist(x[:72].T),method='average')
    key=cut_tree(tree,n_clusters=4).flatten()
    groups=sorted(np.where(key==i)[0].tolist() for i in range(4))
    z=np.array([x[:,g].mean(1) for g in groups]).T
    return dict(axis=atomic,pair=pairs,cluster=rules(z)),groups

def predict(x,y,n):
    banks0,_=banks(x)
    for name,m in banks0.items():
        m=np.concatenate([m,1-m])
        score=(m[:,:n]==y[:n]).sum(1)
        yield name,m[score.argmax()]
        yield name+'vote',((m[score==score.max()].mean(0))>.5).astype(int)
    for name,cls in [('linear',RidgeClassifier(alpha=100)),('svm',SVC(C=4)),
                     ('forest',ExtraTreesClassifier(n_estimators=80,random_state=0,n_jobs=1))]:
        yield name,(cls.fit(x[:n],y[:n]).predict(x) if len(set(y[:n]))>1 else np.full(len(x),y[0]))

def reference(x,g,flip,law):
    a,b,c,d=x[:,g].mean(2).T
    return ((a>b) if law==0 else (abs(a-b)>abs(c-d))).astype(int)^flip

if __name__=='__main__':
    for site,im in enumerate(load_sample_images().images):
        for law,seed in it.product(range(2),range(910,918)):
            x,y,g,f=table(im,seed,law)
            for n in [8,16,32]:
                preds=dict(predict(x,y,n),reference=reference(x,g,f,law))
                print(json.dumps(dict(site=site,law=law,seed=seed,n=n,correct={
                    k:int((v[72:]==y[72:]).sum()) for k,v in preds.items()})),flush=True)
