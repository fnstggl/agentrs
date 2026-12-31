"""Independent abstract editor, frame encoder and typed D01 reader."""
from collections import Counter
from itertools import permutations
import hashlib
import json

import numpy as np

KINDS=('Keep','Flip','Clear','Subscribe','Share')
NAMES=range(4)
BLANK=(0,tuple(NAMES))
LABELS=[(d,s) for d,s in permutations(NAMES,2)]
BASIC=list(range(8))+[8+4*i+j for i,j in LABELS]+list(range(24,28))


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(v):
    return hashlib.sha256(v if isinstance(v,bytes) else canonical(v)).hexdigest()


def predicate(rule,ctx):
    selected={j for j in range(12) if (1<<j)&ctx}
    return any(a in selected and b in selected and c not in selected for a,b,c in rule)


def encode(word,limit=12):
    check(type(word) is list and 1<=len(word)<=limit+1,'edit count')
    tokens=[]
    for q,op in enumerate(word):
        check(type(op) is list and len(op) in (1,2,3) and all(type(x) is int for x in op)
              and op[0] in NAMES and (len(op)==1)==(q==len(word)-1),'frame')
        if len(op)==1:
            tokens.append(24+op[0])
        elif len(op)==2:
            i,v=op
            check(v in (0,1),'set')
            tokens.append(2*i+v)
        else:
            i,j,x=op
            check(j in NAMES and j!=i and 0<=x<4096,'copy')
            tokens.extend((64+(x&63),128+(x>>6),8+4*i+j))
    return tokens


def price(words):
    check(len(words)<=32,'purchases')
    sizes=Counter(len(op) for line in words for op in line)
    tokens=sum(len(encode(z,5)) for z in words)
    return dict(readings=sizes[1],resets=len(words),edits=sizes[2]+sizes[3],
                settings=sizes[1]+2*sizes[2]+14*sizes[3],tokens=tokens)


def reversal(bits,labels):
    score=sum(1 if a!=b else -1 for a,b in zip(bits,labels,strict=True))
    return int(score>0)


def marks(bits):
    return [(bits>>j)&1 for j in NAMES]


def relabel(labels):
    # Canonical representatives are the smallest current group members.
    return tuple(labels.index(v) for v in labels)


def step(kind,state,token,fire):
    data,bindings=state
    b=list(bindings)
    if token<8:
        d,bit=divmod(token,2)
        if kind=='Subscribe':
            recipients=[i for i in NAMES if i==d or b[i]==d]
            b[d]=d
        elif kind=='Share':
            recipients=[i for i in NAMES if b[i]==b[d]]
        else:
            recipients=[d]
        for i in recipients:
            data=(data&~(1<<i))|(bit<<i)
    elif token<24 and kind!='Clear':
        d,s=divmod(token-8,4)
        check(d!=s,'self copy')
        data=(data&~(1<<d))|(((data>>s)&1)<<d)
        if kind=='Subscribe':
            b[d]=s if fire else d
        if kind=='Share':
            b[d]=b[s] if fire else 4
            b=relabel(b)
    return data,tuple(b)


def inspect(spec,word):
    law,rule,flip=spec
    check(law in KINDS and flip in (0,1),'spec')
    encode(word)
    state=BLANK
    path=[]
    for op in word[:-1]:
        token=(2*op[0]+op[1]) if len(op)==2 else 8+4*op[0]+op[1]
        state=step(law,state,token,len(op)==3 and predicate(rule,op[2]))
        path.append(marks(state[0]))
    return path,((state[0]>>word[-1][0])&1)^flip


def registers(kind,state):
    data,b=state
    out=marks(data)
    if kind not in KINDS[3:]:
        return out
    for j in NAMES:
        if kind=='Share':
            affected=[i for i in NAMES if b[j]==b[i]]
        else:
            affected=[i for i in NAMES if i==j or b[i]==j]
        out.append(sum(1<<i for i in affected))
    return out


def reachable(kind):
    states={BLANK:0}
    queue=[BLANK]
    for state in queue:
        for token in BASIC[:-4]:
            for flag in (False,True):
                after=step(kind,state,token,flag)
                if after not in states:
                    states[after]=1+states[state]
                    queue.append(after)
    return states


def integer(x):
    check(type(x) is int and -2**31<=x<2**31,'integer')
    return x


class Machine:
    def __init__(self,raw):
        obj=json.loads(raw)
        check(type(raw) is bytes and raw==canonical(obj) and len(raw)<=1000000 and
              set(obj)=={'initial','nodes','out'},'graph framing')
        self.initial=obj['initial']
        check(type(self.initial) is list and len(self.initial)<=32,'register limit')
        for v in self.initial:
            integer(v)
        nodes=obj['nodes']
        check(type(nodes) is list and 0<len(nodes)<=256,'node limit')
        self.ops=[]
        self.types=[]
        self.writes={}
        lengths=[]
        def ref(k,t=int):
            check(0<=integer(k)<len(self.types) and self.types[k] is t,'typed reference')
        for node in nodes:
            check(type(node) is list and 1<=len(node)<=4,'instruction')
            op,*a=node
            typ=int
            if op=='input':
                check(not a,'input')
            elif op=='constant':
                value,=a
                integer(value)
            elif op in ('read','write'):
                check(0<=integer(a[0])<len(self.initial),'cell')
                if op=='write':
                    cell,source=a
                    ref(source)
                    check(cell not in self.writes,'two writes')
                    self.writes[cell]=source
                    typ=None
                else:
                    check(len(a)==1,'read')
            elif op in ('combine','compare'):
                u,v=a
                ref(u)
                ref(v)
                if op=='compare':
                    typ=bool
            elif op=='affine':
                v,m,b=a
                ref(v)
                integer(m)
                integer(b)
            elif op=='gather':
                i,table=a
                ref(i)
                check(type(table) is list and 1<=len(table)<=16384,'lookup length')
                lengths.append(len(table))
                a[1]=np.array([integer(v) for v in table],dtype=np.int64)
            elif op=='select':
                i,j,k=a
                ref(i,bool)
                ref(j)
                ref(k)
            else:
                raise ValueError('outside integer editor instruction set')
            self.ops.append((op,a))
            self.types.append(typ)
        self.out=obj['out']
        ref(self.out)
        check(len(nodes)+sum(lengths)<=65536,'D01 static limit')
        self.cost=dict(cells=len(self.initial),nodes=len(nodes),entries=sum(lengths),tables=len(lengths),
                       longest=max(lengths,default=0),charge=len(nodes)+sum(lengths),bytes=len(raw))

    def deps(self,cut=None):
        atoms=[]
        for j,(op,a) in enumerate(self.ops):
            if j==cut:
                d={'gate'}
            elif op=='input':
                d={'token'}
            elif op=='constant':
                d=set()
            elif op=='read':
                d={a[0]}
            elif op=='write':
                d=atoms[a[1]]
            elif op in ('gather','affine'):
                d=atoms[a[0]]
            else:
                d=set().union(*(atoms[i] for i in a))
            atoms.append(d)
        return atoms

    def tick(self,prior,token,probe=None):
        before=np.asarray(prior,dtype=np.int64)
        x=np.asarray(token,dtype=np.int64)
        check(before.shape==x.shape+(len(self.initial),),'batch framing')
        later=before.copy()
        v=[]
        for op,a in self.ops:
            if op=='input':
                y=x
            elif op=='constant':
                y=a[0]
            elif op=='read':
                y=before[...,a[0]]
            elif op=='write':
                later[...,a[0]]=v[a[1]]
                y=None
            elif op=='compare':
                y=v[a[0]]==v[a[1]]
            elif op=='select':
                y=np.where(v[a[0]],v[a[1]],v[a[2]])
            elif op=='combine':
                y=v[a[0]]+v[a[1]]
            elif op=='affine':
                y=v[a[0]]*a[1]+a[2]
            elif op=='gather':
                address=v[a[0]]
                check(np.min(address)>=0 and np.max(address)<len(a[1]),'gather')
                y=a[1][address]
            if op in ('combine','affine'):
                check(np.min(y)>=-2**31 and np.max(y)<2**31,'arithmetic overflow')
            v.append(y)
        return later,np.broadcast_to(v[self.out],x.shape),None if probe is None else v[probe]

    def run(self,words):
        batches=list(map(encode,words))
        n=np.array(list(map(len,batches)))
        x=np.full((len(n),n.max()),24,dtype=np.int64)
        for i,w in enumerate(batches):
            x[i,:len(w)]=w
        state=np.tile(self.initial,(len(x),1))
        answers=np.empty_like(x)
        for j,command in enumerate(x.T):
            state,answers[:,j],_=self.tick(state,command)
        return answers[np.arange(len(x)),n-1].tolist()
