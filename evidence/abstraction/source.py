"""Judge only. Independent numerical library, no learned primitive IDs."""
import numpy as np
from scipy.spatial import distance
from itertools import combinations

METRICS=[distance.cityblock,distance.chebyshev,distance.euclidean]
WIRINGS=list(combinations(range(4),2))

def answer(x,metric,left):
    right=[i for i in range(4) if i not in left]
    return int(metric(*x[:,left].T)>metric(*x[:,right].T))

def challenge(xs):
    return np.array([[answer(x,m,w) for x in xs] for m in METRICS for w in WIRINGS])

def suffix_witness():
    common=np.zeros((4,4),int)
    one=np.vstack([common,[7,0,0,0],[0,0,0,0]])
    two=np.vstack([common,[0,0,7,0],[0,0,0,0]])
    assert np.array_equal(one[:4],two[:4])
    return [[answer(x,m,(0,1)) for x in (one,two)] for m in METRICS]
