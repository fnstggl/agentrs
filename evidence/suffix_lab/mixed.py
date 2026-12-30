"""Learn delayed effects directly, without an idle button."""
from collections import Counter,deque
from itertools import product
from .algebra import operators,associative,closure,consistent,KEYS,L,observed
from lab.merge_transducer import learn

def different(a,b):
    seen={(0,0)}
    q=list(seen)
    while q:
        u,v=q.pop()
        for x in range(3):
            y,h=a[u][x]
            z,j=b[v][x]
            if y!=z:return True
            if (h,j) not in seen:
                seen.add((h,j));q.append((h,j))
    return False

def catalog(cost):
    kept=[]
    for op in operators():
        cost['generated']+=1
        if not associative(op,cost):
            cost['associativity']+=1;continue
        if any(a[0]==b[0] or b[0]==c[0] for a,b,c in op):
            cost['singular']+=1;continue
        if all(different(op,p) for p in kept):kept.append(op)
        else:cost['duplicate']+=1
    return kept

def undo(y,rule):
    h=0
    out=[]
    for v in y:
        b=v^((rule>>h)&1)
        h=(2*h+b)%4
        out.append(b)
    return tuple(out)

def wrap(g,rule):
    if not rule:return g
    Q=deque([(0,0)])
    idx={(0,0):0}
    T=[]
    while Q:
        i,h=Q.popleft()
        row=[]
        for b,j in g[i]:
            k=(j,(2*h+b)%4)
            if k not in idx:
                idx[k]=len(idx);Q.append(k)
            row.append((b^((rule>>h)&1),idx[k]))
        T.append(row)
    return T

def single(w,d,K,op,bill):
    # Future positions cannot affect earlier columns. The leading unknown
    # at d is zero here. Complementing it complements the answer exactly
    # once because each column is bijective and the future is causal.
    tail=[]
    for j in range(d,-1,-1):
        x=K[w[j]]
        s=0
        z=[]
        for i in range(d-j+1):
            a=x[i] if i<len(x) else 0
            b=tail[i-1] if i else 0
            t,s=op[s][a+b]
            z.append(t)
        bill['columns']+=len(z)
        tail=z
    return tail[-1]

def recover(op,data,bill):
    K=[[] for _ in KEYS]
    for d in range(L):
        v=[None]*4
        for i,(w,y) in enumerate(data):
            k=w[0]
            z=y[d]^single(w,d,K,op,bill)
            if v[k] is not None and z!=v[k]:return None,('conflict',d,i)
            v[k]=z
        if None in v:return None,('partial',d)
        for k,b in enumerate(v):K[k].append(b)
    return K,None

class Solver:
    def __init__(self):
        self.bill=Counter()
        self.ops=catalog(self.bill)
        self.rejected={}
        self.valid={}
        self.previous=[]
        self.partial=[]
    def advance(self,rows):
        observed(rows)
        if self.previous!=rows[:len(self.previous)]:raise ValueError('not extension')
        n=len(self.previous)
        self.partial=[]
        for rule in range(16):
            data=[(w,undo(y,rule)) for w,y in rows]
            for j,op in enumerate(self.ops):
                key=(rule,j)
                if key in self.rejected:
                    self.bill['pruned']+=1;continue
                if key in self.valid:
                    K,G=self.valid[key]
                    self.bill['reused']+=1
                    if consistent(G,rows[n:],self.bill):continue
                    self.rejected[key]=('new contradiction',n)
                    del self.valid[key]
                    continue
                K,why=recover(op,data,self.bill)
                if K is None:
                    if why[0]=='partial':self.partial.append(key)
                    else:self.rejected[key]=why
                    continue
                H=closure(op,K,self.bill)
                if H is None:
                    self.rejected[key]=('resource',len(rows));continue
                G=wrap(H,rule)
                if not consistent(G,rows,self.bill):raise AssertionError('bad inversion')
                self.valid[key]=(K,G)
        self.previous=list(rows)
        return self
    def select(self,fallback,plain=False):
        choices=[(len(T),r,j,T) for (r,j),(K,T) in self.valid.items() if not plain or r==0]
        if not choices:return fallback,None
        _,r,j,G=min(choices)
        return G,dict(rule=r,op=self.ops[j],taps=self.valid[r,j][0])
    def record(self):
        return dict(work=dict(self.bill),lost=[[r,j,*v] for (r,j),v in self.rejected.items()],
                    pending=self.partial,survive=list(self.valid))

def solve_equations(rows):
    """Privileged rival. Simultaneous linear equations modulo 2**word length."""
    A=[[sum(1<<i for i,x in enumerate(w) if x==k) for k in KEYS] for w,_ in rows]
    mod=1<<L
    work=Counter()
    solutions=[]
    for r in range(16):
        M=[a+[sum(b<<i for i,b in enumerate(undo(y,r)))] for a,(_,y) in zip(A,rows)]
        for j in KEYS:
            k=next((i for i in range(j,len(M)) if M[i][j]%2),None)
            if k is None:
                work['deficient']+=1;break
            M[j],M[k]=M[k],M[j]
            s=pow(M[j][j],-1,mod)
            M[j]=[(v*s)%mod for v in M[j]]
            for i,m in enumerate(M):
                if i!=j:M[i]=[(a-m[j]*b)%mod for a,b in zip(m,M[j])]
            work['row_ops']+=len(M)
        else:
            if any(m[-1] for m in M[4:]):
                work['conflict']+=1;continue
            weights=[m[-1] for m in M[:4]]
            if max(weights)>=96:
                work['cap']+=1;continue
            g=[[((s+x)%2,(s+x)//2) for x in weights] for s in range(max(1,max(weights)))]
            h=wrap(g,r)
            if not consistent(h,rows,work):raise AssertionError('equations')
            solutions.append((len(h),r,weights,h))
    work['solutions']=len(solutions)
    if solutions:
        _,r,w,g=min(solutions)
        return g,dict(work=work,rule=r,weights=w)
    return None,dict(work=work)

def reduced(rows):
    # Exact elimination on 4 variables, retaining even pivots. Branch only
    # on unresolved bounded residues. Each equation is modulo a power of 2.
    from math import gcd
    M=[(a,y,1<<L) for a,y in rows]
    levels=[]
    while M:
        nxt=[]
        for a,y,mod in M:
            common=gcd(mod,*a)
            if y%common:return []
            if common!=mod:nxt.append(([x//common for x in a],y//common,mod//common))
        if not nxt:break
        nxt.sort(key=lambda z:-z[2])
        a,y,mod=nxt[0]
        j=next(i for i,x in enumerate(a) if x%2)
        s=pow(a[j],-1,mod)
        a=[x*s%mod for x in a]
        y=y*s%mod
        levels.append((j,a,y,mod))
        M=[([(x-b[j]*v)%m for x,v in zip(b,a)],(z-b[j]*y)%m,m) for b,z,m in nxt[1:]]
    pivot={j for j,*_ in levels}
    free=[i for i in KEYS if i not in pivot]
    def candidates(n,w):
        if not n:
            yield w;return
        j,a,y,mod=levels[n-1]
        z=(y-sum(b*x for b,x in zip(a,w)))%mod
        for v in range(z,96,mod):
            yield from candidates(n-1,w[:j]+[v]+w[j+1:])
    def generate():
        for t in product(range(96),repeat=len(free)):
            w=[0]*4
            for j,v in zip(free,t):w[j]=v
            yield from candidates(len(levels),w)
    return generate()

def strong(rows):
    g,b=solve_equations(rows)
    if not b['work']['deficient']:return g,b
    A=[[sum(1<<i for i,x in enumerate(w) if x==k) for k in KEYS] for w,_ in rows]
    work=b['work']
    best=None
    for r in range(16):
        M=[(a,sum(b<<i for i,b in enumerate(undo(y,r)))) for a,(_,y) in zip(A,rows)]
        for n,weights in enumerate(reduced(M)):
            if n>=1024:
                work['limit']+=1;break
            work['alternatives']+=1
            t=[[((s+x)%2,(s+x)//2) for x in weights] for s in range(max(1,max(weights)))]
            h=wrap(t,r)
            if not consistent(h,rows,work):raise AssertionError('reduction')
            item=(len(h),r,weights,h)
            if best is None or item[:3]<best[:3]:best=item
    if best is None:return None,b
    _,r,w,g=best
    return g,dict(work=work,rule=r,weights=w)
