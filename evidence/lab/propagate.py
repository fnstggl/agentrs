"""Infer shared delayed dependencies from scalar pulse responses. D09 development.
Only the delay relation survives export. Every tariff is refitted from zero.
"""
from fractions import Fraction as F
from itertools import product
from .graph import Program,check
import numpy as np

class Space:
    """Online elimination. Each retained equation is a constraint on future programs."""
    def __init__(self,d):
        self.d=d
        self.lines={}
        self.broken=False
        self.reject=0
        self.work=0

    def subtract(self,row,j,basis):
        self.work+=len(row)
        return [x-row[j]*y for x,y in zip(row,basis)]

    def add(self,window):
        if self.broken:
            return
        row=list(map(F,window))
        for j,b in self.lines.items():
            if row[j]:
                row=self.subtract(row,j,b)
        j=next((i for i,v in enumerate(row[:-1]) if v),None)
        if j is None:
            self.broken=bool(row[-1])
            return
        row=[v/row[j] for v in row]
        for k,b in self.lines.items():
            if b[j]:
                self.lines[k]=self.subtract(b,j,row)
        self.lines[j]=row

    def fill(self):
        if self.broken:
            return []
        free=[i for i in range(self.d) if i not in self.lines]
        ans=[]
        # Bias only on missing degrees of freedom. Pivots can infer larger factors.
        for trial in product((0,-1,1),repeat=len(free)):
            x=[0]*self.d
            for k,v in zip(free,trial):
                x[k]=v
            for k,b in self.lines.items():
                x[k]=b[-1]-sum(b[j]*x[j] for j in free)
            self.work+=1
            if any(F(a).denominator!=1 for a in x) or sum(map(abs,x))>6:
                self.reject+=1
            else:
                ans.append(tuple(map(int,x)))
        return ans

def fold(a,z,c):
    """Age one tick, inject event c. Columns indexed by event type."""
    w=np.roll(z,1,axis=0)
    w[0]=0
    w+=np.array(a,dtype=np.int64)[:,None]*z[-1]
    if c:
        w[0,c-1]+=1
    return w

def features(a,word):
    z=np.zeros((len(a),3),dtype=np.int64)
    for c in word:
        z=fold(a,z,c)
    return z.ravel()

def pulse(c,k):
    return (c,)+(0,)*k

def safe(a):
    v=np.zeros((len(a),1),dtype=np.int64)
    v[0]=1
    for _ in range(32):
        v=fold(a,v,0)
        if abs(v).max()>1024:
            return False
    return True

def simple(a):
    return (len(a),sum(map(abs,a)),sum(v!=0 for v in a),a)

class Editor:
    def __init__(self):
        self.rows=[[],[],[]]
        self.spaces=[Space(d) for d in range(1,6)]
        self.offers=self.rejected=0
    def hear(self,i,y):
        seq=self.rows[i]
        seq.append(y)
        for s in self.spaces:
            if len(seq)>s.d:
                s.add(seq[-s.d-1:])
    def candidates(self):
        out=[]
        for s in self.spaces:
            if s.d>min(map(len,self.rows)):
                break
            if out and s.d>len(out[0])+1:
                break
            for a in s.fill():
                self.offers+=1
                if safe(a):
                    out.append(a)
                else:
                    self.rejected+=1
        return sorted(out,key=simple)
    def choose(self,blind=False):
        sizes=list(map(len,self.rows))
        cand=self.candidates()
        def prediction(a,r):
            return sum(v*x for v,x in zip(a,r[-len(a):]))
        pred=[[prediction(a,r) for r in self.rows] for a in cand]
        # Split graph predictions. Never let one channel get over two probes ahead.
        count=len(pred)
        votes=np.array([2.**(-sum(map(abs,a))-2*(len(a)-len(cand[0]))) for a in cand])
        def split(i):
            groups={}
            for v,row in zip(votes,pred):
                groups[row[i]]=groups.get(row[i],0.)+v
            return 1-sum((v/votes.sum())**2 for v in groups.values()) if count else 0.
        score=[split(i) for i in range(3)]
        eligible=[i for i in range(3) if sizes[i]<=min(sizes)+(0 if blind else 1)]
        j=max(eligible,key=lambda i:(0 if blind else round(score[i],10),-sizes[i],-i))
        return j,dict(size=sizes,choice=j,score=score,programs=count,
                      rivals=[[list(a),p[j]] for a,p in zip(cand,pred)])
    def lock(self):
        found=self.candidates()
        return found[0] if found else (0,)*min(map(len,self.rows))
    def cost(self):
        return dict(valid=self.offers-self.rejected,
                    rejected=self.rejected+sum(s.reject for s in self.spaces),
                    steps=sum(s.work for s in self.spaces))

def refit(a,rows):
    A=np.stack([features(a,x) for x,y in rows])
    y=np.array([y for x,y in rows])
    return np.rint(np.linalg.lstsq(A,y,rcond=None)[0]).astype(int).tolist()

def emit(a,head):
    """Compile polynomial shift into delayed registers plus a replaceable linear readout."""
    nodes=[]
    def add(*v):
        nodes.append(list(v))
        return len(nodes)-1
    d=len(a)
    check(len(head)==3*d)
    symbol=add('input')
    zero=add('constant',0)
    one=add('constant',1)
    if 3*d>32:
        check(not any(a))
        prior=symbol
        y=zero
        for j in range(d):
            cell=add('read',j)
            add('write',j,prior)
            prior=cell
            y=add('combine',y,add('gather',cell,[0]+head[3*j:3*j+3]))
        return Program(dict(initial=[0]*d,nodes=nodes,out=y))
    cells=[add('read',j) for j in range(3*d)]
    # Emit the whole transition before touching a single readout coefficient.
    for j in range(3*d):
        i,c=divmod(j,3)
        base=cells[j-3] if i else add('select',add('compare',symbol,add('constant',c+1)),one,zero)
        if a[i]:
            term=add('affine',cells[3*d-3+c],a[i],0)
            base=add('combine',base,term)
        add('write',j,base)
    y=zero
    for cell,w in zip(cells,head):
        y=add('combine',y,add('affine',cell,int(w),0))
    return Program(dict(initial=[0]*len(cells),nodes=nodes,out=y))
