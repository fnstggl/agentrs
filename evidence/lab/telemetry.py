"""D01 pair composition and deterministic fresh two-bin calibration."""
import numpy as np
from bookflow.compile import Emitter
from telemetry.interface import PAIRS, valid
from .graph import Program, check
from .integer_batch import run

LEVELS = np.array([(f,100-m) if s==0 else (100-f,m)
                   for s in range(2) for f in (2,5,10) for m in (2,5,10)],float)/100


def build(posted, edges, edit='intact'):
    """Use the same work for each pair slot even when two slots become identical."""
    check(type(posted) is bool and type(edges) is list and 1<=len(edges)<=32)
    check(all(type(m) is int and m in PAIRS for m in edges) and edges==sorted(set(edges)))
    check(edit in ('intact','cut','sham','clock'))
    e = Emitter()
    token = e.node('input')
    zero,one = e.literal(0),e.literal(1)
    low = e.eq(e.gather(token,[0]*256+[1]*256),one)
    top = e.cell()
    high = e.read(top)
    e.write(top,e.choose(low,high,token))
    ref,reading,delta = [],[],[]
    for bit in range(16):
        cell = e.cell()
        ref.append((cell,e.read(cell)))
        src = high if bit>=8 else token
        v = e.gather(src,[(i>>(bit%8))&1 for i in range(256 if bit>=8 else 512)])
        reading.append(v)
        delta.append(e.choose(e.eq(v,ref[-1][1]),zero,one))
    count = zero
    for mask in edges:
        i,j = [b for b in range(16) if mask>>b&1]
        if edit=='cut':
            i,j = 0,1
        elif edit=='sham':
            i,j = j,i
        # No common subexpression elimination on these interchangeable slots.
        index = len(e.nodes)
        e.nodes.extend([['compare',delta[i],one],['select',index,delta[j],zero],
                        ['combine',count,index+1]])
        count = index+2
    event = e.gather(count,[0]+[1]*len(edges))
    flag = e.choose(low,event if posted and edit!='clock' else one,zero)
    store = e.eq(flag,one)
    for (cell,old),v in zip(ref,reading):
        e.write(cell,e.choose(store,v,old))
    return e.finish(event)


def execute(raw, words):
    p = Program.load(raw)
    check(p.dump()==raw and len(words)>0)
    n = len(words[0])
    check(n in (8,24))
    for w in words:
        valid(w,n)
    a = np.asarray(words,np.int64)
    inp = np.stack([a>>8,256+(a&255)],axis=-1).reshape(len(a),-1)
    z = run(p,inp)[:,1::2]
    check(np.all((z==0)|(z==1)))
    return z


def fit(z, y):
    check(all(type(v) is int and v in (0,1) for b in y for v in b))
    z = np.asarray(z)
    check(z.shape==np.shape(y) and z.dtype.kind=='i' and np.all((z==0)|(z==1)))
    p = LEVELS[:,z.flatten()]
    ll = np.log(np.where(np.ravel(y),p,1-p)).sum(axis=1)
    a = np.exp(ll-ll.max())
    return (a@LEVELS)/a.sum()
