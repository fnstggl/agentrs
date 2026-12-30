"""Invert an unknown sibling against all paid observations simultaneously.
Masks represent syntax, never a partition by equality on the current tape."""
from core import *
from collections import Counter
from time import process_time

def vocabulary():
    leaves=list(range(8))
    shallow=[(op,i,j) for op in OPS for i in leaves for j in leaves if op==4 or i<=j]
    deep=[(op,i,j) for op in OPS for i in leaves for j in shallow]
    deep.extend((4,j,i) for i in leaves for j in shallow)
    return leaves+shallow+deep

def flat(x,terms):
    # Level ordered. Compute each syntactic primitive once.
    x=np.asarray(x,dtype=np.int16)
    a=np.empty((len(terms),len(x)),np.int16)
    a[:8]=x.T
    base=8
    for end in (252,len(terms)):
        if end<=base:continue
        for k in OPS:
            ix=np.flatnonzero(xop[base:end]==k)+base
            a[ix]=calc(k,a[left[ix]],a[right[ix]])
        base=end
    return a

T=vocabulary()
indices={p:i for i,p in enumerate(T)}
xop,left,right=np.array([(-1,-1,-1) if type(p)==int else (p[0],indices[p[1]],indices[p[2]]) for p in T]).T
# The first layer is 5*36+64, in addition to eight leaves.
assert len(T)==252+244*56 and left[252:].max()<252 and right[252:].max()<252

def inverse(k,z,t,eq,le,universe):
    # Return the exact support of b satisfying op(z,b)==t.
    if k==0:return 0 if z<t else (universe^le[t-1] if t and z==t else universe if z==t else eq[t])
    if k==1:return 0 if z>t else le[t] if z==t else eq[t]
    if k==2:return (eq[z-t] if z>=t else 0)|(eq[z+t] if z+t<=255 else 0)
    if k==3:return (universe^le[254-z] if z<255 else universe) if t==255 else eq[t-z] if z<=t else 0
    if k==4:return (universe^le[z-1] if z else universe) if not t else eq[z-t] if z>=t else 0
    if k==5:
        u=2*t-z
        return (eq[u] if 0<=u<256 else 0)|(eq[u+1] if -1<=u<255 else 0)
    if k==6:return le[z] if not t else eq[t+z] if t+z<=255 else 0
    raise ValueError(k)

def combine(k,p,q):
    return (4,q,p) if k==6 else (k,p,q)

class Column:
    def __init__(self,scores,y):
        self.y=y
        groups=np.zeros((256,len(scores)),dtype=np.uint8)
        groups[scores,np.arange(len(scores))]=1
        self.eq=[int.from_bytes(w,'little') for w in np.packbits(groups,axis=1,bitorder='little')]
        self.le=[]
        v=0
        for mask in self.eq:
            v|=mask
            self.le.append(v)
        self.universe=v
        self.cache={}
    def filter(self,k,z):
        key=256*k+z
        if key not in self.cache:
            self.cache[key]=inverse(k,z,self.y,self.eq,self.le,self.universe)
        return self.cache[key]

class Index:
    def __init__(self):
        self.cols=[]
        self.values=None
        self.rows=[]
        self.count=Counter()
        self.universe=(1<<len(T))-1
        self.cpu=0.
    def extend(self,paid):
        start=process_time()
        x,y=zip(*paid)
        assert self.rows or not any(x[0])
        if not self.rows:self.offset=y[0]
        y=[int(t)-self.offset for t in y]
        if min(y)<0 or max(y)>255:raise ValueError('out of range')
        mat=flat(x,T)
        self.values=mat if not self.rows else np.column_stack((self.values,mat))
        for t,v in zip(y,mat.T):
            self.cols.append(Column(v,t))
        self.rows.extend(paid)
        self.count['atoms']+=(len(T)-8)*len(paid)
        self.cpu+=process_time()-start
    def masks(self,k,values):
        mask=self.universe
        for a,c in zip(values,self.cols,strict=True):
            mask &= c.filter(k,int(a))
            self.count['intersections']+=1
            if not mask:break
        return mask
    def collect(self,extra=(),limit=None):
        t=process_time()
        clauses=[]
        values=self.values
        terms=T
        if extra:
            x=np.asarray([v for v,y in self.rows],dtype=np.int16)
            values=np.vstack((values,np.stack([run(g,x) for g in extra])))
            terms=T+list(extra)
        self.count['left_terms']+=len(terms)
        y=np.array([c.y for c in self.cols])
        for j in np.flatnonzero((values==y).all(1)):
            clauses.append((cost(terms[j]),terms[j],None,None))
        start=len(terms) if limit is None else min(limit,len(terms))
        for i in range(start):
            p=terms[i]
            for k in range(6+(i>=len(T))):
                m=self.masks(k,values[i])
                if m:
                    low=(m&-m).bit_length()-1
                    clauses.append((1+cost(p)+cost(T[low]),combine(k,p,T[low]),(k,p),m))
        self.count['clauses']+=len(clauses)
        self.count['compatible']+=sum(m.bit_count() if m is not None else 1 for _,_,_,m in clauses)
        clauses.sort(key=lambda a:a[0])
        self.cpu+=process_time()-t
        return clauses
