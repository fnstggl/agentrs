"""Independent line predicates, paired starts and D01 arithmetic."""
from functools import lru_cache
from itertools import product
import gzip
import hashlib
import json
import math
import numpy as np

LAWS=('Keep','Invert','Rewire','Sequence','Concurrent')
U=4095
OPEN=[[0]*8,[U]*8]


def check(flag,why):
    if not flag:
        raise ValueError(str(why))


def raw(obj):
    return json.dumps(obj,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def sha(obj):
    return hashlib.sha256(obj if type(obj) is bytes else raw(obj)).hexdigest()


def load(base,name):
    b=gzip.decompress((base/(name+'.json.gz')).read_bytes())
    data=json.loads(b)
    check(b==raw(data) and [(d['g'],d['k']) for d in data]==list(product(range(527400,527408),LAWS)),
          'archive coverage')
    return data


def fee(d,limit=math.inf):
    check(set(d)=={'wall','cpu','kib'} and all(math.isfinite(v) and v>=0 for v in d.values())
          and type(d['kib']) is int and d['kib']>0,'fee')
    return d['cpu']<=limit and d['kib']<=524288


def total(*charges):
    for c in charges:
        fee(c)
    return dict(cpu=sum(v['cpu'] for v in charges),wall=sum(v['wall'] for v in charges),
                kib=max(v['kib'] for v in charges))


def prices(n):
    return dict(orders=n,resets=n,fields=96*n,values=16*n,commits=8*n,requests=n,
                actions=26*n,replies=8*n)


def target(g,k):
    rng=np.random.Generator(np.random.PCG64(g))
    ids=tuple(rng.permutation(12)[:9].tolist())
    if k in LAWS[:2]:
        return (0,),int(k=='Invert')
    return ((ids[-1],) if k=='Rewire' else (int(k=='Concurrent'),*ids)),int(rng.integers(2))


def valid(spec):
    check(all(type(j) is int for j in spec),'integers')
    if len(spec)==1:
        check(0<=spec[0]<12,'wire')
    else:
        check(len(spec)==10 and spec[0] in (0,1) and len(set(spec[1:]))==9
              and all(0<=i<12 for i in spec[1:]),'span')


def marks(spec,x):
    # A held start means a qualifying suffix through the immediately
    # preceding tick. The end mark sees both holds before any new writes.
    valid(spec)
    w=np.asarray(x)
    if len(spec)==1:
        return ((w>>spec[0])&1).astype(bool)
    family,*ids=spec
    a,b,c,d=[((w>>i)&1 > 0)&((w>>j)&1 == 0) for i,j in zip(ids[:8:2],ids[1:8:2])]
    e=(w>>ids[8])&1
    x0=x1=False
    ans=np.zeros(w.shape,bool)
    for j in range(w.shape[1]):
        ready=x1 if not family else x0&x1
        ans[:,j]=ready&(e[:,j]!=0)
        start=c[:,j] if family else c[:,j]&x0
        x1=start|(x1&~d[:,j])
        x0=a[:,j]|(x0&~b[:,j])
    return ans


def goals(record):
    g,k=record['g'],record['k']
    w=np.random.default_rng(g+200000).integers(4096,size=(128,24))
    coins=np.random.default_rng(g+210000).random((64,23,12))
    flags=((w[64:,:,None]>>np.arange(12))&1)
    for j in range(1,24):
        flags[:,j]=np.where(coins[:,j-1]<.4,flags[:,j],flags[:,j-1])
    w[64:]=(flags*(1<<np.arange(12))).sum(2)
    a,b=target(g,k)
    y=marks(a,w)^bool(b)
    check(w.tolist()==record['x'] and y.astype(int).tolist()==record['y'],'future data')
    fee(record['cost'])
    return y


def tree(spec):
    valid(spec)
    if len(spec)==1:
        return spec[0]
    family,i,j,b0,b1,c0,c1,d0,d1,e=spec
    cond=lambda u,v:['and',u,['not',v]]
    first=['hold',cond(i,j),cond(b0,b1)]
    second=cond(c0,c1)
    stop=cond(d0,d1)
    both=['and',first,['hold',second,stop]] if family else ['hold',['and',first,second],stop]
    return ['and',both,e]


def build(expr):
    # Reconstruct references in expression traversal order with
    # common-subexpression elimination except for explicit writes.
    layout={'initial':[],'nodes':[]}
    positions={}
    def push(*op):
        if op[0]!='write' and op in positions:
            return positions[op]
        index=len(layout['nodes'])
        layout['nodes'].append(list(op))
        positions[op]=index
        return index
    line=push('input')
    low,high=[push('constant',j) for j in (0,1)]
    def cond(i):
        return push('compare',i,high)
    def rec(node):
        if type(node) is int:
            check(0<=node<12,'decoder')
            return push('gather',line,node)
        tag,*parts=node
        v=list(map(rec,parts))
        if tag=='vote':
            check(1<=len(v)<=5,'size of vote')
            k=v[0]
            for a in v[1:]:
                k=push('combine',k,a)
            return push('gather',k,tuple(int(i>len(v)//2) for i in range(len(v)+1)))
        if tag=='not':
            return push('select',cond(v[0]),low,high)
        a,b=v
        if tag=='and':
            return push('select',cond(a),b,low)
        check(tag=='hold','operation')
        j=len(layout['initial'])
        layout['initial'].append(0)
        old=push('read',j)
        start,cancel=cond(a),cond(b)
        stay=push('select',cancel,low,old)
        value=push('select',start,high,stay)
        push('write',j,value)
        return old
    layout['out']=rec(expr)
    return layout


@lru_cache(None)
def field(j):
    return [(i//(1<<j))%2 for i in range(4096)]


def program(entry,expr):
    check(raw(entry['tree'])==raw(expr),'AST')
    expected=build(expr)
    check(raw(expected)==raw(entry['compact']),'compact graph')
    restored=[]
    charge=0
    for node in entry['compact']['nodes']:
        if node[0]=='gather':
            _,source,address=node
            tab=field(address) if type(address) is int else address
            charge+=len(tab)
            node=['gather',source,tab]
        restored.append(node)
    buf=raw(dict(expected,nodes=restored))
    count=len(restored)
    cells=len(expected['initial'])
    check(entry['sha']==sha(buf) and entry['size']==len(buf),'D01 bytes')
    check((count,cells,count+charge)==(entry['nodes'],entry['cells'],entry['units'])
          and count<=256 and cells<=32 and count+charge<=65536,'D01 size')
    return restored,cells,expected['out']


def execute(compiled,x):
    nodes,cells,end=compiled
    inputs=np.asarray(x)
    previous=[0]*cells
    out=[]
    # Parallelize across independent words, retaining one pending store
    # buffer per event. Every word starts from the specified zero cells.
    code=[(op,[args[0],np.asarray(args[1])] if op=='gather' else args)
          for op,*args in nodes]
    for tick in inputs.T:
        update=previous.copy()
        values=[]
        for op,q in code:
            if op=='input':
                v=tick
            elif op=='constant':
                v=q[0]
            elif op=='read':
                v=previous[q[0]]
            elif op=='write':
                update[q[0]]=values[q[1]]
                v=None
            elif op=='compare':
                v=values[q[0]]==values[q[1]]
            elif op=='select':
                v=np.where(values[q[0]],values[q[1]],values[q[2]])
            elif op=='combine':
                v=values[q[0]]+values[q[1]]
            else:
                check(op=='gather','unsupported instruction')
                v=q[1][values[q[0]]]
            values.append(v)
        previous=update
        out.append(values[end])
    return np.stack(out,axis=1)


def committee(specs,x):
    return (2*sum(marks(q,x).astype(int) for q in specs)>len(specs)).astype(int)


def readout(z,y):
    wrong=int(np.sum(z!=y))
    flip=int(wrong>z.size/2)
    return dict(flip=flip,errors=wrong if not flip else z.size-wrong,train=sha(z.astype('u1').tobytes()))
