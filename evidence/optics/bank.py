"""Design measurement. Compute attainable accuracy, ignore search difficulty."""
import numpy as np
from itertools import product
from PIL import Image,ImageFilter
from optics.survey import ims,X
for r in range(2,6):
 best=np.full(4,513)
 top=[None]*4
 ys=np.array([[int((im.resize((1,1),fx).getpixel((0,0)) if isinstance(fx,Image.Resampling) else im.filter(fx).getpixel((1,1)))>=128) for im in ims] for fx in [Image.Resampling.BILINEAR,ImageFilter.GaussianBlur(.8),ImageFilter.SMOOTH,ImageFilter.GaussianBlur(1.)]])
 V=np.array(list(product(range(1,r+1),repeat=9)),np.int8)
 for w in np.array_split(V,len(V)//4000+1):
    P=((w.astype(float)@(X*2-1).T)>=0).astype(float)
    error=(P@(1.-2.*ys).T)+ys.sum(1)[None,:]
    for i in range(4):
        j=error[:,i].argmin()
        if error[j,i]<best[i]:best[i]=error[j,i];top[i]=w[j].tolist()
 print(r,best,top,flush=True)
