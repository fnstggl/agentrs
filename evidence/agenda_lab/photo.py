"""Actual L-mode image operations. Only the caller knows the effects chain."""
from PIL import Image,ImageChops as C
import numpy as np

def process(i,side,words):
    def mean(x,y):return C.add(x,y,scale=2.0)
    order=np.random.default_rng([991,i]).permutation(8)
    if side:order=order.copy();order[0],order[7]=order[7],order[0]
    imgs=[Image.fromarray(u.copy().reshape(1,-1)) for u in np.array(words,dtype=np.uint8).T[order]]
    a,b,c,d,e,f,g,h=imgs
    if i%3==0:
        z=mean(C.difference(a,b),c)
        z=mean(C.lighter(z,d),e)
        return np.asarray(C.difference(mean(C.darker(z,f),g),h)).ravel().tolist()
    if i%3==1:
        z=C.difference(mean(a,b),c)
        z=C.darker(mean(z,d),e)
        return np.asarray(mean(C.difference(C.lighter(z,f),g),h)).ravel().tolist()
    z=C.subtract(C.add(a,b),c)
    z=mean(C.difference(z,d),e)
    return np.asarray(C.difference(mean(C.difference(z,f),g),h)).ravel().tolist()

def examples(i):
    r=np.random.default_rng([2781,i])
    initial=r.integers(0,256,(8,8),dtype=np.int16)
    initial[0]=0
    # Matched channel swap in the initial pair. No port ID to the learner.
    u,v=np.random.default_rng([991,i]).permutation(8)[[0,7]]
    initial[:,u]=initial[:,v]
    late=r.integers(0,256,(16,8),dtype=np.int16)
    grades=r.integers(0,256,(256,8),dtype=np.int16)
    return initial.tolist(),late.tolist(),grades.tolist()
