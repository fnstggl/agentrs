"""Compose groups, compare their outputs and compile a single D01 circuit."""
from .circuit import bundles,emit
from .search import number
from lab.graph import Program,check
from pathlib import Path
from time import process_time_ns
import numpy as np
import json,subprocess,sys

def compile_groups(groups):
    p=json.loads(emit((None,None,0)))
    graph=p['nodes']
    if not groups:return Program(p).dump()
    check(len(groups) in (2,3) and all(len(g)==5 for g in groups))
    check(len({j for g in groups for j in g})==5*len(groups))
    graph.pop()
    def put(*args):
        graph.append(list(args))
        return len(graph)-1
    def bit(j):
        i,r=divmod(int(j),6)
        return put('gather',i+1 if i<28 else 0,[(v>>r)&1 for v in range(64)])
    def total(a):
        x=a[0]
        for v in a[1:]:x=put('combine',x,v)
        return x
    terms=[]
    for g in groups:
        terms.append(put('gather',total([bit(i) for i in g]),[0,0,0,1,1,1]))
    p['out']=put('gather',total(terms),[1]+[0]*(len(groups)-1)+[1])
    return Program(p).dump()

def deploy(arms,X,y,Q):
    graphs={k:compile_groups(g) for k,g in arms.items()}
    msg=json.dumps([graphs,bundles(X),y.tolist(),bundles(Q)])
    return json.loads(subprocess.check_output([sys.executable,'-I','-S','-B',
        str(Path(__file__).with_name('child.py'))],input=msg.encode()))

def moments(X,y):
    x=X.astype(float)*2-1
    q=(y.astype(float)-y.mean())/max(.01,float(y.std()))
    M=(x.T*q)@x/len(x)
    np.fill_diagonal(M,0)
    return M

def canonical(groups):
    return tuple(sorted(tuple(sorted(map(int,g))) for g in groups))

def top(z,k):
    return np.argpartition(-z,k-1)[:k]

def initial(M,rng,k,seq,policy):
    # Complementary spectral starts, high-leverage rows and noise.
    # Then coordinate ascent on the sum of between-group associations.
    if policy is None:
        if seq%4==0:
            v=np.linalg.eigh(M)[1][:,-1]
            score=v if v.sum()>=0 else -v
        elif seq%4==1:score=(M**2).sum(1)
        elif seq%4==2:score=np.sort(M,axis=1)[:,-5:].sum(1)
        else:score=M.sum(1)
    else:
        score=policy
    z=(score-np.mean(score))/max(1e-8,np.std(score))
    z+=rng.gumbel(size=len(M))*[.06,.25,.5,.85][seq%4]
    g=top(z,k*5)
    rng.shuffle(g)
    g=g.reshape(k,5)
    for step in range(3):
        for j in rng.permutation(k):
            other=np.delete(g,j,axis=0).ravel()
            rank=M[other].sum(0)
            rank+=z*(.06 if policy is not None else .02)
            rank[other]=-np.inf
            g[j]=top(rank,5)
    return canonical(g)

class Fit:
    def __init__(self,X,y):
        self.x=[number(w) for w in X.T]
        self.n=len(y)
        self.y=number(y)
        self.cache={}
        self.tests=0
        self.hits=0
        self.mask=(1<<self.n)-1

    def output(self,g):
        med=[]
        for row in g:
            if row not in self.cache:
                a,b,c,d,e=(self.x[i] for i in row)
                s=a^b^c
                u=(a&b)|(c&(a^b))
                v=(s&d)|(e&(s^d))
                self.cache[row]=(u&v)|((s^d^e)&(u|v))
            med.append(self.cache[row])
        if not med:return self.x[84]
        diff=med[0]^med[1]
        if len(med)==3:diff|=med[1]^med[2]
        return self.mask^diff

    def loss(self,g):
        self.tests+=1
        err=(self.output(g)^self.y).bit_count()
        self.hits+=int(err in (0,self.n))
        return min(err,self.n-err)

    def climb(self,start,rng,sweeps=2):
        g=[list(q) for q in start]
        L=self.loss(start)
        for _ in range(sweeps):
            change=False
            for j in rng.permutation(len(g)*5):
                a,b=divmod(int(j),5)
                used={v for row in g for v in row}
                choice=old=g[a][b]
                for v in range(169):
                    if v in used:continue
                    g[a][b]=v
                    q=self.loss(tuple(tuple(sorted(row)) for row in g))
                    if q<L:
                        L,choice=q,v
                        if L==0:break
                g[a][b]=choice
                change|=choice!=old
                if L==0:break
            if not change or L==0:break
        return canonical(g)

def fit(X,y,nstarts=4,policy=None,warm=(),seed=19,ks=(2,3),random=False):
    t=process_time_ns()
    r=np.random.default_rng(seed)
    M=moments(X,y)
    H=Fit(X,y)
    solutions={():H.loss(())}
    attempts=[]
    if H.loss(())>0:
        for i in range(nstarts):
            for k in ks:
                prior=[g for g in warm if len(g)==k]
                if i<len(prior):
                    g=prior[i]
                elif random:
                    g=canonical(r.choice(169,k*5,replace=False).reshape(k,5))
                else:
                    g=initial(M,r,k,i,policy)
                loss=H.loss(g)
                h=H.climb(g,r)
                solutions[h]=H.loss(h)
                attempts.append((g,loss,h,solutions[h]))
            if not min(solutions.values()):break
    order=sorted(solutions,key=lambda g:(solutions[g],len(g),g))
    best=order[0]
    return best,dict(loss=solutions[best],tests=H.tests,unique_votes=len(H.cache),attempts=attempts,
               cpu_ns=process_time_ns()-t,front=order[:5])
