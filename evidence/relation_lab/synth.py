"""Output obligations drive arithmetic growth and Boolean composition."""
from itertools import combinations
from functools import lru_cache
from random import Random
from collections import Counter
import json
import numpy as np

def check(ok):
    if not ok:raise ValueError('invalid proposal')

def canonical(a):
    return a if next(t for t in a if t)>0 else tuple(-t for t in a)

def grow(a):
    for i,x in enumerate(a):
        if x:continue
        for v in (1,-1):
            yield canonical(a[:i]+(v,)+a[i+1:])

BASE=tuple(tuple(int(k==i)-int(k==j) for k in range(7)) for i,j in combinations(range(7),2))
def descendants(depth):
    seen=set(BASE)
    layer=list(BASE)
    for i in range(depth):
        layer=sorted({q for a in layer for q in grow(a)}-seen)
        seen.update(layer)
    return sorted(seen,key=lambda a:(sum(map(abs,a)),a))

def matrix(atoms,x):
    return np.asarray(atoms,dtype=np.int16)@np.asarray([(*r,1) for r in x],dtype=np.int16).T==0

def masks(arr):
    return [int.from_bytes(r,'little') for r in np.packbits(arr,axis=1,bitorder='little')]

def truth(y):
    return sum(int(v)<<i for i,v in enumerate(y))

def pred(g,tab):
    result=0
    for clause in g:
        p=-1
        for atom in clause:p&=tab[atom]
        result|=p
    return result

def eval_many(gs,x):
    atoms=sorted({a for g in gs for c in g for a in c})
    if not atoms:return np.zeros((len(gs),len(x)),dtype=np.uint8)
    tab=dict(zip(atoms,masks(matrix(atoms,x))))
    y=[pred(g,tab).to_bytes((len(x)+7)//8,'little') for g in gs]
    return np.unpackbits(np.frombuffer(b''.join(y),dtype=np.uint8).reshape(len(gs),-1),axis=1,bitorder='little')[:,:len(x)]

def stamp(g):
    return tuple(sorted(set(tuple(sorted(set(c))) for c in g)))

def size(g):
    return len(g)+sum(sum(map(abs,a)) for c in g for a in c)

def compile_graph(g,edit='live'):
    # Last incoming position is current. Five delayed cells hold the others.
    nodes=[]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    col=[add('read',4-i) for i in range(5)]+[add('input'),add('constant',1)]
    for j in range(5):add('write',j,col[5-j])
    zero=add('constant',0)
    one=col[-1]
    cache={}
    changed=False
    def expr(args):
        v=col[args[0]]
        for i in args[1:]:
            v=add('combine',v,col[i])
        return v
    value=zero
    order=sorted({a for c in g for a in c},key=lambda a:(-sum(map(abs,a)),a))
    for i,a in enumerate(order):
        lhs,rhs=([j for j,x in enumerate(a) if x==v] for v in (1,-1))
        if i==0 and edit=='cut':
            if max(len(lhs),len(rhs))>1:
                (lhs if len(lhs)>1 else rhs).pop()
            else:
                rhs=lhs[:]
        u,v=expr(lhs),expr(rhs)
        if i==0 and edit=='sham':u=add('affine',u,1,0)
        cache[a]=add('compare',u,v)
    for c in g:
        part=one
        for a in c:part=add('select',cache[a],part,zero)
        value=add('select',add('compare',part,one),one,value)
    check(len(nodes)<=256)
    return json.dumps(dict(initial=[0]*5,nodes=nodes,out=value),separators=(',',':'),sort_keys=True)

def evidence(g,m,goal,full):
    p=pred(g,m)
    pos=goal.bit_count()
    neg=(full^goal).bit_count()
    tp=(goal&p).bit_count()
    fp=(p&(full^goal)).bit_count()
    return [tp/max(1,pos),fp/max(1,neg),(tp+neg-fp)/(pos+neg),float(p==goal),
            float(fp==0),float(tp==pos),tp/(tp+fp+1),min(1,pos/5),
            len(g),sum(map(len,g)),size(g),sum(abs(a[-1]) for c in g for a in c),
            sum(sum(x!=0 for x in a)>2 for c in g for a in c),
            len({j for c in g for a in c for j,x in enumerate(a[:6]) if x}),
            float(bool(g) and len(g)>1),float(any(len(c)>1 for c in g)),
            float(not g),float(p==0),float(p==full)]
def quality(p,y,full):
    return ((y&~p).bit_count()/max(1,y.bit_count())+
            (p&~y).bit_count()/max(1,(full^y).bit_count()))

class Editor:
    def __init__(self,weights=None,fixed=False,seed=0):
        self.x=[]
        self.y=[]
        self.m={}
        self.history=[]
        self.weights=weights
        self.fixed=fixed
        self.seed=seed
        self.bill=Counter()
        self.parents=[]
    def index(self,aa):
        new=sorted(set(aa)-self.m.keys())
        if not new:return
        self.m.update(zip(new,masks(matrix(new,self.x))))
        self.bill['atom_rows']+=len(new)*len(self.x)
    def observe(self,x,y):
        check(len(x)==len(y) and not set(x)&set(self.x))
        if self.m:
            for a,p in zip(self.m,masks(matrix(list(self.m),x))):
                self.m[a]|=p<<len(self.x)
            self.bill['atom_rows']+=len(self.m)*len(x)
        self.x.extend(x)
        self.y.extend(y)
    def build(self,width=16,depth=2,mode='guided'):
        self.index(BASE)
        y=truth(self.y)
        full=(1<<len(self.y))-1
        rnd=Random(self.seed+len(self.y))
        def rating(a):
            return quality(self.m[a],y,full)+.006*sum(map(abs,a))
        front=list(BASE)
        pool=set(BASE)
        self.bill['calls']+=1
        if not self.fixed:
            for h in range(depth):
                ranked=sorted(front,key=lambda a:(rating(a),a))
                if mode=='random':rnd.shuffle(ranked)
                chosen=ranked if mode=='wide' else ranked[:width]
                # One new term on either side of an earlier equality.
                proposals=[p for a in chosen for p in grow(a)]
                front=sorted(set(proposals))
                self.bill.update(proposed=len(proposals),duplicate=len(proposals)-len(front))
                self.index(front)
                pool.update(front)
        known=set(self.history)
        pool.update(a for g in known for c in g for a in c)
        self.index(pool)
        order=sorted(pool,key=lambda a:(rating(a),a))
        if mode=='random':rnd.shuffle(order)
        # Subgoals: clear a false alarm by conjunction, or cover a
        # missed positive by disjunction. Keep distinct syntax on collisions.
        candidates={(),*known}
        first=order[:width*2]
        for a in order:candidates.add(((a,),))
        for i,a in enumerate(first):
            for b in first[:i]:
                candidates.add(stamp(((a,b),)))
                candidates.add(stamp(((a,),(b,))))
        def rate(g):
            return quality(pred(g,self.m),y,full)+.003*size(g)
        for _ in range(2):
            top=sorted(candidates,key=lambda g:(rate(g),g))[:width]
            extra=set()
            for g in top:
                if not g:continue
                p=pred(g,self.m)
                missed=y&~p
                excess=p&~y
                for a in first:
                    if missed&self.m[a]:
                        extra.add(stamp((*g,(a,))))
                    if excess&~self.m[a]:
                        for i,c in enumerate(g):
                            extra.add(stamp((*g[:i],(*c,a),*g[i+1:])))
            candidates.update(extra)
            self.bill['composed']+=len(extra)
        self.bill['programs']+=len(candidates)
        ranked=sorted(candidates,key=lambda g:(rate(g),g))[:max(48,width*4)]
        # Reserve representatives for disconfirmed atoms and keep a null.
        ranked=list(dict.fromkeys(ranked+[()] + [((a,),) for a in order[:12]]))
        z=np.array([evidence(g,self.m,y,full) for g in ranked])
        base=-np.array([rate(g) for g in ranked])
        score=base if self.weights is None else z@self.weights
        ix=np.argsort(-score,kind='stable')
        self.history=[ranked[i] for i in ix[:width]]
        self.parents=first
        self.bill['traversals']+=sum(map(size,candidates))
        return [ranked[i] for i in ix],z[ix],score[ix]
