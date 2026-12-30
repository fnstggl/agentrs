"""Independent integer references. No access to the editor."""
from itertools import combinations
from lab.graph import Program
from practice import base,gate

def inv(ops,j):
    ops.extend([['compare',j,2],['select',len(ops),1,2]])
    return len(ops)-1

def circuit(kind):
    ops,b=base()
    conj=lambda a,c:gate(ops,a,c,0)
    union=lambda a,c:gate(ops,a,c,1)
    if kind in ('overflow','less'):
        a,x,c,y=b
        if kind=='less':
            a,x=inv(ops,a),inv(ops,x)
        incoming=conj(a,c)
        v=union(conj(x,y),conj(union(x,y),incoming))
    elif kind=='pair':
        neg=[inv(ops,i) for i in b]
        v=1
        for ix in combinations(range(4),2):
            a,c,d,e=[b[i] if i in ix else neg[i] for i in range(4)]
            v=union(v,conj(conj(a,c),conj(d,e)))
    else:raise KeyError(kind)
    return Program(dict(nodes=ops,initial=[],out=v))

def oracle(kind,bit,w,flip=False):
    s=w[-1]
    if bit>=0:s=(s&~(1<<bit))|(w[-2]&(1<<bit))
    x,y=s%4,s//4
    v={'overflow':x+y>=4,'less':x<y,'pair':s.bit_count()==2}[kind]
    return int(v)^int(flip)
