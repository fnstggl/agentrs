"""Predictive registers with sparse editable Boolean updates. No device imports."""
from itertools import product
import json
import numpy as np
from .graph import check, Program, index
from .policy import Margins, investigate, STOP
from .schema import View, Goal


def structure(raw):
    d=json.loads(raw)
    n=len(d['initial'])
    check(2<=n<=8 and not any(d['initial']))
    edges=d['edges']
    check(len(edges)==n and all(len(r)==4 and all(not b or i==-1 for i,b in r) for r in edges))
    # The prior favors changing a single update per reversible command.
    keys=[a for a in range(4) if sorted(r[a][0] for r in edges)==list(range(n))]
    check(len(keys)==2)
    return n,edges,keys


def compile_edit(raw,edits,head=(0,0)):
    n,e,keys=structure(raw)
    nodes=[]
    seen={}
    def emit(*op):
        if op not in seen:
            seen[op]=len(nodes)
            nodes.append(op)
        return seen[op]
    x=emit('input')
    v=[emit('read',j) for j in range(n)]
    patch={}
    for a,i,j,k in edits:
        check(a in keys and (a,i) not in patch)
        p=v[e[index(i,n)][a][0]]
        q=v[index(j,n)]
        index(k,16)
        # Canonical decision diagram over two old bits. Reduce redundant branches.
        def branch(bit,lo,hi):
            if lo==hi:
                return lo
            if (lo,hi)==(emit('constant',0),emit('constant',1)):
                return bit
            return emit('select',emit('compare',bit,emit('constant',0)),lo,hi)
        t=[emit('constant',(k>>z)&1) for z in range(4)]
        patch[a,i]=branch(p,branch(q,*t[:2]),branch(q,*t[2:]))
    for i,row in enumerate(e):
        r=[patch.get((a,i),emit('constant',b) if src<0 else v[src])
           for a,(src,b) in enumerate(row)]
        z=r[-1]
        for a in range(2,-1,-1):
            if r[a]!=z:
                z=emit('select',emit('compare',x,emit('constant',a)),r[a],z)
        emit('write',i,z)
    j,b=head
    out=v[index(j,n)]
    if index(b,2):
        out=emit('affine',out,-1,1)
    return Program(dict(initial=[0]*n,nodes=[list(o) for o in nodes],out=out))


def fit(raw,edits,rows):
    # Fresh sparse signed readout. A fixed feature order resolves ties.
    p=compile_edit(raw,edits)
    counts=np.zeros(len(p.initial),int)
    for w,y in rows:
        st=p.initial
        for a in w:
            st=p.step(st,a)[0]
        counts+=np.array(st)!=index(y,2)
    loss=np.minimum(counts,len(rows)-counts)
    j=int(loss.argmin())
    return (j,int(2*counts[j]>len(rows)))


class Search:
    """Factor the hypothesis space across commands until a probe couples them."""
    def __init__(self,raw):
        n,e,self.keys=structure(raw)
        self.raw=raw
        self.n=n
        self.spec=[]
        self.tables=[]
        self.work=0
        states=np.arange(1<<n,dtype=np.int64)
        for a in range(4):
            base=0
            choices=[()]
            for i,r in enumerate(e):
                s,b=r[a]
                base=base+(((states>>s)&1) if s>=0 else b)*(1<<i)
                if a in self.keys:
                    for j,k in product(range(n),range(16)):
                        # Require the newly connected input to matter on some contrast.
                        if j!=s and (k^(k>>1))&5:
                            choices.append((a,i,j,k))
            self.spec.append(choices)
            table=np.empty((len(choices),len(states)),np.uint8)
            table[0]=base
            for z,(_,i,j,k) in enumerate(choices[1:],1):
                t=2*((base>>i)&1)+((states>>j)&1)
                table[z]=(base&~(1<<i))|(((k>>t)&1)<<i)
            self.tables.append(table)
        self.m=len(self.spec[self.keys[0]])
        self.lib=np.array([(u,0,0) for u in range(self.m)]+
                          [(0,v,0) for v in range(1,self.m)]+
                          [(0,0,j) for j in range(1,2*n)],int)
        self.codes=np.array([[0 if i==0 else 1 if self.spec[a][i][3] in (5,10)
                              else 2 for i in range(self.m)] for a in self.keys])
        # A bit-read shift coordinate is a readout, never a structural edit.
    def preds(self,H,words):
        I={self.keys[i]:H[:,i] for i in range(2)}
        j=H[:,2]
        out=[]
        for w in words:
            s=np.zeros(len(H),np.uint8)
            for a in w:
                s=self.tables[a][I.get(a,0),s]
            out.append(((s>>(j//2))&1)^(j%2))
            self.work+=len(H)*len(w)
        return np.array(out,dtype=np.int8)
    def cross(self,u,v):
        return np.column_stack((np.repeat(u,len(v)),np.tile(v,len(u)),np.zeros(len(u)*len(v),int)))
    def start(self,rows):
        # Learn residuals independently, including changes that only coexist.
        ok=[]
        for t,a in enumerate(self.keys):
            data=[(w,y) for w,y in rows if self.keys[1-t] not in w]
            x=np.arange(self.m)
            h=np.zeros((len(x),3),int)
            h[:,t]=x
            ok.append(x[self.agree(h,data)])
        h=self.cross(*ok)
        h=h[self.agree(h,[(w,y) for w,y in rows if all(a in w for a in self.keys)])]
        lit=self.lib[self.lib[:,2]!=0]
        return np.concatenate([h,lit[self.agree(lit,rows)]])
    def agree(self,H,rows):
        if not rows or not len(H):
            return np.ones(len(H),bool)
        return (self.preds(H,[w for w,_ in rows])==np.array([y for _,y in rows])[:,None]).all(0)
    def edits(self,h):
        return [self.spec[a][i] for a,i in zip(self.keys,h) if i]
    def depth(self,h):
        return self.codes[0,h[:,0]]+self.codes[1,h[:,1]]
    def mass(self,h):
        # Uniform over patch counts then uniform over syntax. Same before replies.
        depth=(h[:,:2]!=0).sum(1)
        w=np.power(float(self.m-1),-depth)/np.where(depth==1,2,1)
        w[depth==0]=1/(2*self.n)
        return w/w.sum()
    def pick(self,H):
        check(len(H)>0)
        return H[self.mass(H).argmax()]


def offers(rng,keys,count,pure=None):
    out=[]
    while len(out)<count:
        size=int(rng.integers(12,29))
        tokens=list(range(4))+list(keys)*2
        if pure is not None:
            tokens=[a for a in tokens if a!=keys[1-pure]]
        w=tuple(map(int,rng.choice(tokens,size)))
        if w not in out and (pure is None or keys[pure] in w):
            out.append(w)
    return out


def matrix(pred,goal,prob):
    # For each proposed question calculate the expected reduction in
    # classification error on future words after observing its bit.
    sx=2.*pred-1
    sy=2.*goal-1
    old=abs(sy@prob)
    gain=(np.maximum(old[:,None],abs((sy*prob)@sx.T))-old[:,None]).mean(0)/2
    balance=1-abs(sx@prob)
    return np.stack([gain,balance],1)


def encode(x,v,a):
    g,b=x[a[1][0]]
    return (('gain',min(12,round(100*g))),('balance',round(10*b)))


def practice(search,rng):
    # Fit the C08 value table on simulated outcomes only. Blind schedule
    # minimizes expected collisions in the same practice population.
    m=search.m
    h=np.vstack((search.lib,
                 np.column_stack((rng.integers(1,m,size=(len(search.lib),2)),np.zeros(len(search.lib),int)))))
    words=offers(rng,search.keys,160)
    p=search.preds(h,words)
    goals=search.preds(h,offers(rng,search.keys,64))
    held=search.preds(h,offers(rng,search.keys,64))
    ids=np.zeros(len(h),int)
    script=[]
    samples=[]
    for t in range(8):
        loss=np.zeros(len(words))
        for k in np.unique(ids):
            take=np.flatnonzero(ids==k)
            unit=np.ones(len(take))/len(take)
            loss+=len(take)*np.square((2.*p[:,take]-1)@unit)
            if len(take)>1 and len(samples)<24000:
                x=matrix(p[:,take],goals[:,take],unit)
                targets=matrix(p[:,take],held[:,take],unit)[:,0]
                samples.extend((encode(x,None,(2,(i,))),float(y)) for i,y in enumerate(targets))
        loss[script]=np.inf
        a=int(loss.argmin())
        script.append(a)
        ids=2*ids+p[a]
    return Margins().fit(samples,.1),[words[i] for i in script]


def acquire(search,model,opening,ask,rng,record,blind=None,cut=False,price=1):
    h=search.start(opening)
    rows=list(opening)
    for turn in range(8):
        words=offers(rng,search.keys,48)
        goals=offers(rng,search.keys,48)
        pred=search.preds(h,words)
        y=search.preds(h,goals)
        prob=search.mass(h)
        x=matrix(pred,y,prob)
        v=View(tuple((i,w) for i,w in enumerate(words)),Goal(0,0),
               tuple((2,(i,)) for i in range(len(words)))+(STOP,),(price,)*len(words)+(0,),8-turn)
        logits=investigate(model,np.zeros_like(x) if cut else x,v,encode)
        # A control may impose a fixed evidence cap irrespective of stop value.
        stop=max(logits.values())<=0
        best=max(range(len(words)),key=lambda j:(logits[2,(j,)],0 if cut else x[j,0]))
        w=words[best] if blind is None else blind[turn]
        col=pred[best] if blind is None else search.preds(h,[w])[0]
        record(dict(w=w,p=float(col@prob),votes=int(col.sum()),size=len(h),
                    top=float(max(logits.values())),stop=bool(stop),choice=best,
                    split=x[best].tolist(),competing=[h[int(np.where(col==i)[0][0])].tolist()
                    if (col==i).any() else None for i in (0,1)]))
        bit=index(ask(w),2)
        h=h[col==bit]
        rows.append((w,bit))
        check(len(h)>0)
    return rows,h
