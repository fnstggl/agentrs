"""Independent implementation of public temporal development *variants*.
Only the experimenter has access to a device. Not a registered source."""
import numpy as np

def device(kind,binding,flip):
    a,b,c,d=map(int,binding)
    def run(word):
        s=0
        for x in word[:-1]:
            i,j,t=(x>>q&1 for q in (a,b,c))
            if kind=='basic':s=i
            elif kind=='retain':s=i&j if t else s
            elif kind=='mark':s=0 if t else s|(i^j)
            elif kind=='clock':s=i|j if t else s
            elif kind=='store':s=0 if t else s|(i|j)
            elif kind=='latch':s=i^j if t else s
            elif kind=='reset':s=0 if t else s|(i&j)
            else:raise ValueError(kind)
        return (word[-1]>>(a if kind=='basic' else d)&1) ^ (s if kind!='basic' else 0) ^ int(flip)
    return run

def draw(seed):
    rng=np.random.default_rng(seed)
    return tuple(map(int,rng.permutation(6)[:4]))

TRAIN=('retain','mark','clock','store')
