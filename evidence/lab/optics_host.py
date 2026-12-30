"""Synthetic scrambled camera with actual library operators. Host only."""
import numpy as np
from PIL import Image,ImageFilter

def make(seed):
    rng=np.random.default_rng(seed)
    perm=rng.permutation(9)
    raw=(np.arange(512)[:,None]>>perm)&1
    # Two axis-only one-dimensional reference operations. No shared radial kernel.
    practice=[]
    for a in [0,1]:
        x=rng.choice(512,size=96,replace=False)
        imgs=raw[x].reshape(-1,3,3)
        y=(imgs.sum(axis=a+1)@np.array([1,3,1])>=8)
        practice.append([(int(j),int(v)) for j,v in zip(x,y)])
    ims=[Image.fromarray(np.uint8(m.reshape(3,3)*255)) for m in raw]
    def bit(f):return np.array([int(f(im)>=128) for im in ims])
    box=bit(lambda im:im.resize((1,1),Image.Resampling.BOX).getpixel((0,0)))
    cases={'keep':box,'invert':1-box,
           'downsample':bit(lambda im:im.resize((1,1),Image.Resampling.BILINEAR).getpixel((0,0))),
           'blur':bit(lambda im:im.filter(ImageFilter.GaussianBlur(.8)).getpixel((1,1))),
           'smooth':bit(lambda im:im.filter(ImageFilter.SMOOTH).getpixel((1,1))),
           'stress':bit(lambda im:im.filter(ImageFilter.GaussianBlur(1.)).getpixel((1,1)))}
    idx=rng.choice(np.flatnonzero(raw.sum(1)==2),size=3,replace=False).tolist()
    return practice,[0,511]+idx+[511-j for j in idx],cases,perm.tolist()
