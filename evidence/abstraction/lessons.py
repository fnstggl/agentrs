"""Practice source only. Neither ASTs nor function names cross the interface."""
import numpy as np

def donors():
    rng=np.random.default_rng(118072)
    samples=[]
    for i in range(6):
        x=rng.integers(0,8,(24,4))
        a,b,c,d=x.T
        y=[np.minimum(abs(a-b),abs(c-d)),np.maximum(np.minimum(a,b),np.minimum(c,d)),
           np.maximum(a,b)+np.maximum(c,d),np.maximum(a+b,c+d),
           np.minimum(a,b)+np.minimum(c,d),(np.maximum(a,b)-np.maximum(c,d))**2][i]
        samples.append((x,y))
    return samples
