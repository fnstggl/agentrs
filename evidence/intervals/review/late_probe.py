"""A fixed design using only the public arithmetic grammar and surrogate devices."""
from math import log2
import numpy as np
if __package__:
    from .arithmetic import classes,matrix
else:
    from arithmetic import classes,matrix

FIRST=[[2,-3,-3,-2,3,3],[-3,3,2,-3,-2,1],[-2,-3,2,3,-3,0],
       [1,2,-2,3,-1,-3],[0,-2,2,-3,3,-3],[3,1,-2,-1,-3,2],
       [-3,-2,-1,3,2,1],[3,1,2,-1,0,-2],[0,3,-3,2,1,0],[-2,1,-3,2,3,-1]]
N=1020
FULL=(1<<N)-1
LG=[0]+[log2(i) for i in range(1,N+1)]


def sketch(seed,n,bind):
    # Matched surrogate twins. Sample the ordered raw grammar before compression.
    rng=np.random.default_rng(seed)
    inds=rng.integers(len(bind),size=(n,4))
    return [(0,0,FULL,FULL,True,feedback,*row) for row in bind[inds].tolist() for feedback in (False,True)]


def pulse(state,v,opening,last):
    masks=[int.from_bytes(x,'little') for x in np.packbits(v>np.arange(-9,9)[:,None],axis=1,bitorder='little')]
    def hot(t):
        if t>=9:return 0
        if t<-9:return FULL
        return masks[t+9]
    e=v.tolist()
    results=[]
    cost=0.
    for a,b,gg,hh,known,fb,g,p,h,q in state:
        if opening:a=b=0; known=True
        if known:
            gt=b if fb else 0
            keep=e[g]<=gt
            u=e[p]+(a if keep else 0)
            ht=a if fb else u
            stay=e[h]<=ht
            w=e[q]+(b if stay else 0)
            # A repeated residue can mask two different updated register states.
            if a and ((a==b and keep==stay) or (a==-b and keep!=stay)):
                known=False
            else:
                if a:gg&=(~hot(gt) if keep else hot(gt))
                if b:hh&=(~hot(ht) if stay else hot(ht))
            a,b=u,w
        cost+=LG[gg.bit_count()]+LG[hh.bit_count()]
        if not last:
            if not known:cost+=0.8
            else:
                cost+=0.16*((a==0)+(b==0)+(abs(a)==abs(b)))
                if fb:cost+=0.1*((abs(a)>=9)+(abs(b)>=9))
        results.append((a,b,gg,hh,known,fb,g,p,h,q))
    return cost,results


def candidates(rng,n):
    rows=rng.integers(-3,4,size=(n,6),dtype=np.int8)
    for i in range(n//4):
        rows[i]=rng.permutation([-3,-2,-1,1,2,3])
    rows[n//4:n//2]=rng.integers(-1,2,size=(n//4,6),dtype=np.int8)
    return rows


def initial():
    return [[[0]*6 for _ in range(8)],[[0]*6 for _ in range(7)]+[[3]*6]]


def design():
    forms,bind,_=classes()
    if len(forms)!=N:raise ValueError('arithmetic classes')
    state=sketch(68476541,192,bind)
    rng=np.random.default_rng(68476542)
    pools=[np.array([FIRST[t//8]],dtype=np.int8) if t%8==0 and t//8<len(FIRST)
           else candidates(rng,32) for t in range(240)]
    values=matrix(forms,np.concatenate(pools))
    seen=0
    jobs=initial()
    for t,pool in enumerate(pools):
        best=float('inf')
        selected=None
        for row in pool:
            cost,updated=pulse(state,values[seen],t%8==0,t%8==7)
            seen+=1
            if cost<best:
                best=cost
                selected=updated,row
        state,row=selected
        if t%8==0:jobs.append([])
        jobs[-1].append(row.tolist())
    return jobs


if __name__=='__main__':
    import json
    print(json.dumps(design(),separators=(',',':')))
