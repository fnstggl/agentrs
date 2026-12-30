from collections import Counter
import numpy as np
from lab.circuit_induce import induce
from .bench import response

def lessons():
    x=np.array([[1.,2.],[3.,1.],[.25,5.],[4.,4.],[2.,.125]])
    return [(x,response((op,0,1),x)) for op in (0,1)]

def learn():
    w=Counter()
    lib=[induce(x,y,w) for x,y in lessons()]
    return tuple(lib),w
