"""Image transactions. Evaluator only. No learner imports."""
import numpy as np
from scipy.ndimage import rank_filter,gaussian_filter

KINDS=('median','median_swap','contrast','contrast_swap','keep','relabel')
def machine(seed,kind):
    if kind not in KINDS:raise ValueError('kind')
    if kind in ('keep','relabel'):return (None,None,int(kind=='relabel'))
    r=np.random.default_rng([9901,seed])
    a,b=[tuple(sorted(map(int,r.choice(49,5,replace=False)))) for i in range(2)]
    if kind.endswith('_swap'):a,b=b,a
    return a,b,3 if kind.startswith('median') else 2

def images(seed,n=32,which=0):
    r=np.random.default_rng([13057,which,seed])
    for i in range(n):
        image=r.standard_normal((13,13))
        if which==2:
            image=gaussian_filter(image,1.12,mode='wrap')
        yield (image>=0).astype(np.uint8),r.choice(169,size=16,replace=False)

def observe(spec,img):
    a,b,t=spec
    if a is None:return img^t
    for stencil,threshold in ((a,t),(b,6-t)):
        m=np.zeros(49,bool)
        m[list(stencil)]=True
        img=rank_filter(img,5-threshold,footprint=m.reshape(7,7),mode='wrap')
    return img

def data(frames,spec):
    x=[];y=[]
    for im,at in frames:
        result=observe(spec,im)
        for pixel in at:
            r,c=divmod(int(pixel),13)
            x.append(np.roll(im,(6-r,6-c),axis=(0,1)).ravel())
            y.append(result[r,c])
    return np.array(x),np.array(y)
