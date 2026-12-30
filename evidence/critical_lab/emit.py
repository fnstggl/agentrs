"""D01 terminal output on a fixed-length stream of ordinary integer durations."""
import json
from functools import lru_cache

def emit(terms,mode='live'):
    nodes=[]
    def op(*x):
        nodes.append(list(x))
        return len(nodes)-1
    now=op('input')
    refs=[op('read',i) for i in range(9)]+[now]
    for i in range(9):op('write',i,refs[i+1])
    if mode=='sham':op('constant',7)
    # Remove the input to one critical branch from the extremum.
    if mode=='cut' and len(terms)>1:terms=terms[1:]
    @lru_cache(None)
    def subset(mask):
        if mask&(mask-1)==0:return refs[mask.bit_length()-1]
        return op('combine',subset(mask&(mask-1)),subset(mask&-mask))
    out=subset(terms[0])
    for m in terms[1:]:
        v=subset(m)
        ix=op('combine',v,op('affine',out,-1,310))
        diff=op('gather',ix,[max(0,t-310) for t in range(621)])
        out=op('combine',out,diff)
    if len(nodes)>256:raise ValueError('node cap')
    return json.dumps(dict(initial=[0]*9,nodes=nodes,out=out),separators=(',',':'))
