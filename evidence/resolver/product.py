"""Integrate a pair of delayed writes over future worlds of public requests."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from .syntax import rules
from .induce import dictionary

# The starting first-flag behavior as a term compiled on all items.
START = (9,1023)
TERMS = (START,)+dictionary(10,3)


@lru_cache(1)
def product():
    path = Path(__file__).resolve().parents[1]/'work'/'.cache'/'resolver'/'product.so'
    f = ct.CDLL(str(path)).interaction
    f.argtypes = [ct.c_int]*6
    f.restype = ct.c_double
    return f


@lru_cache(1)
def gram():
    p = product()
    mask = np.array([m for _,m in TERMS[1:121]])
    overlap = np.bitwise_count(mask[:,None]&mask).astype(int)
    g = np.empty((len(TERMS),len(TERMS)))
    g[0,0] = .5
    for i,r in enumerate(rules()):
        a = slice(1+i*120,1+(i+1)*120)
        g[0,a] = g[a,0] = p(START[0],r,1023,7,12,18)
        for j,s in enumerate(rules()[:i+1]):
            b = slice(1+j*120,1+(j+1)*120)
            row = np.array([p(r,s,7,7<<(3-k),12,18) for k in range(4)])
            g[a,b] = g[b,a] = row[overlap]
    g.setflags(write=False)
    return g
