"""Development evaluator. Only arrays of anonymous measurements leave here."""
import numpy as np

def table(image,seed,law):
    rng=np.random.default_rng(seed)
    h,w=image.shape[:2]
    y,x=np.mgrid[1:h-1:4,1:w-1:4]
    pos=rng.choice(y.size,(200,4),replace=False)
    y,x=y.ravel()[pos],x.ravel()[pos]
    def gray(a,b):
        return image[y+a,x+b].astype(float) @ np.array([.299,.587,.114])
    centers=gray(0,0)
    q=np.stack([gray(i,j) for i,j in ((0,1),(0,-1),(1,0),(-1,0))],2)
    order=rng.permutation(16)
    cols=np.rint(q.reshape(200,16)[:,order]*30/255).astype(int)
    a,b,c,d=centers.T
    answer=(a>b) if law==0 else (abs(a-b)>abs(c-d))
    flip=int(rng.integers(2))
    labels=answer.astype(int)^flip
    return cols,labels,np.argsort(order).reshape(4,4),flip
