"""Separate coefficient lookups. Never combine two virtual gates after an intervention."""
from .graph import Program,check
from .regulated import PRODUCT,CURVE


def build(weights,output=1):
    check(type(weights) is list and len(weights)==18 and type(output) is int and output in (-1,1))
    check(all(type(q) is list and len(q)==3 and all(type(c) is int and -32<=c<=32 for c in q)
              for q in weights))
    def slot(j):
        return [weights[t//2][j]*(1 if j==1 else 2*(t%2)-1) for t in range(36)]
    v=Program(dict(initial=[0],nodes=[
        ['input'],['gather',0,slot(0)],['gather',0,slot(1)],['gather',0,slot(2)],
        ['combine',2,3],['affine',4,65,4192],['read',0],['combine',5,6],
        ['gather',7,list(PRODUCT)],['affine',1,32,3072],['combine',9,8],
        ['gather',10,list(CURVE)],['write',0,11],['affine',11,output,0]],out=13))
    check(len(v.ops)==14 and sum(len(t[2]) for t in v.ops if t[0]=='gather')==14638)
    return v
