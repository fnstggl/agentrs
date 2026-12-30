"""Practice-only source characterization. No reader input."""
from PIL import Image,ImageFilter
import numpy as np
from collections import Counter
from itertools import product
X=np.array(list(product(range(2),repeat=9)))
ims=[Image.fromarray((x*255).astype(np.uint8).reshape(3,3)) for x in X]
for proc in [*Image.Resampling, *[ImageFilter.GaussianBlur(x) for x in [.55,.7,.8,.9,1.,1.1,1.25]],ImageFilter.SMOOTH,ImageFilter.SHARPEN,ImageFilter.EDGE_ENHANCE,ImageFilter.BLUR]:
 def call(im):
    if isinstance(proc,Image.Resampling):return im.resize((1,1),proc).getpixel((0,0))
    return im.filter(proc).getpixel((1,1))
 v=np.array(list(map(call,ims)))
 z=v>=128
 print(proc.name if isinstance(proc,Image.Resampling) else str(proc).split(' object')[0],len(set(v)),(z!=(X.sum(1)>=5)).sum(),(z!=X[:,4]).sum(),(z@X).tolist(),flush=True)
