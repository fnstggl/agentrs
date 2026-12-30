"""Exact rays for positive affine readouts on a frozen count representation.
Only four groups. Every inequality has small integer coefficients.
"""
import numpy as np
from .quotient import counts,check,emit,refit,geometry

class Region:
    def __init__(self,g):
        self.g=g
        self.z=np.column_stack((counts(g),-np.ones(512,dtype=int))).astype(np.int64)
        self.r=np.eye(len(g)+1,dtype=np.int64)
        self.constraints=self.r.copy()
        self.work=0
        self.pairs=0
        self.dropped=0

    def clip(self,v):
        """Cut a pointed cone. Adjacent rays have a common face of
        dimension two, hence share at least d-2 tight inequalities.
        Test adjacency combinatorially, with no floating tolerances.
        """
        d=self.r@v
        self.work+=self.r.size
        if max(d)<=0:
            return False
        if min(d)>=0:
            return True
        tight=self.r@self.constraints.T==0
        self.work+=self.r.size*len(self.constraints)
        rows=[*self.r[d>=0]]
        for i in np.flatnonzero(d<0):
            for j in np.flatnonzero(d>0):
                self.pairs+=1
                both=tight[i]&tight[j]
                if both.sum()<len(v)-2 or tight[:,both].all(1).sum()>2:
                    self.dropped+=1
                    continue
                ray=d[j]*self.r[i]-d[i]*self.r[j]
                ray//=np.gcd.reduce(ray)
                rows.append(ray)
        self.r=np.array(rows)
        self.constraints=np.vstack((self.constraints,v))
        # Integer audit. Extreme rays are minors of a matrix of dimension
        # at most four, with entries bounded in absolute value by nine.
        check(0<=self.r.min() and self.r.max()<=24*9**4)
        check((self.r@self.constraints.T>=0).all())
        return True

    def add(self,j,t):
        return self.clip(self.z[j]*(2*t-1))

    def forecast(self):
        f=self.z@self.r.T
        self.work+=self.z.size*len(self.r)
        lo=f.min(1)
        hi=f.max(1)
        return f,(lo<0)&(hi>0)

    def propose(self):
        f,amb=self.forecast()
        if not amb.any():return None
        p=(f>0).sum(1)
        n=(f<0).sum(1)
        # Prefer a split supported by many witnesses on either side.
        j=int(np.argmax(np.minimum(p,n)*(len(self.r)+1)+np.maximum(p,n)))
        check(amb[j])
        # Interior witnesses close to each extreme. A slight interior
        # perturbation preserves the strict signs of the selected test.
        def witness(k):
            v=self.r.sum(0)
            a=abs(int(self.z[j]@v))+1
            return (v+a*self.r[k]).tolist()
        return j,witness(f[j].argmin()),witness(f[j].argmax()),int(amb.sum())

    def solution(self):
        v=self.r.sum(0)
        check((self.constraints@v>0).all())
        return v.tolist()

def fit(g,rows):
    r=Region(g)
    flip=rows[0][1]
    for i,y in rows:
        if not r.add(i,y^flip):return None
    return r.solution(),flip

def compile_affine(g,h,cut=False):
    # Preserve exactly the old graph body, including channel wiring.
    import json
    from itertools import product
    from .graph import Program
    w,flip=h
    raw=json.loads(emit(geometry(g),([1]*len(g),flip,0),cut).dump())
    raw['nodes'][-1][-1]=[flip^int(sum(x*a for x,a in zip(c,w))>=w[-1])
                          for c in product(*(range(m.bit_count()+1) for m in g))]
    return Program(raw)
