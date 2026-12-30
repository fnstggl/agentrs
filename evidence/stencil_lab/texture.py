"""Evaluator. Mechanical extraction of one translated patch per output site."""
import numpy as np
from scipy.ndimage import rank_filter
from .images import images

KINDS=('two','three','keep','relabel')
def device(seed,kind):
    a=np.random.default_rng([99381,seed]).permutation(169)
    if kind in ('keep','relabel'):return (),int(kind=='relabel')
    groups=2 if kind=='two' else 3
    return tuple(tuple(sorted(map(int,a[j*5:j*5+5]))) for j in range(groups)),0

def see(spec,img):
    groups,inv=spec
    if not groups:return img^inv
    layers=[]
    for g in groups:
        shape=np.zeros(169,bool)
        shape[list(g)]=True
        layers.append(rank_filter(img,2,footprint=shape.reshape(13,13),mode='wrap'))
    return (np.ptp(np.array(layers),axis=0)==0).astype(np.uint8)^inv

def frames(seed,kind,block):
    spec=device(seed,kind)
    for img,sites in images(seed,32 if block==0 else 8,block):
        answers=see(spec,img)
        X=[];Y=[]
        for p in sites:
            i,j=divmod(int(p),13)
            X.append(np.roll(img,(6-i,6-j),axis=(0,1)).flatten())
            Y.append(answers[i,j])
        yield np.array(X),np.array(Y)

def sample(seed,kind,blocks):
    data=[r for b in blocks for r in frames(seed,kind,b)]
    return tuple(np.concatenate(x) for x in zip(*data))
