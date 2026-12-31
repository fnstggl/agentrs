"""D01 residual-length programs. Delayed stores only, no host API."""
import numpy as np
from bookflow.compile import Emitter
from .graph import Program,check
from .integer_batch import run
from bitcost.interface import validate


def build(kind,groups,level):
    check(kind in ('Raw','Reverse','Level','Delta','Trend'))
    check(type(groups) is list and len(groups)==36 and all(type(i) is int and 0<=i<6 for i in groups))
    check(type(level) is int and (1<=level<=15 if kind=='Level' else level==0))
    e = Emitter()
    raw = e.node('input')
    value = e.gather(raw,[x%16 for x in range(576)]+[0])
    if kind in ('Delta','Trend'):
        channel = e.gather(raw,[i//16 for i in range(576)]+[0])
        cell = e.gather(channel,groups)
        first = e.bank([0]*6)
        previous = e.load(first,cell)
        e.store(first,cell,value)
        if kind=='Trend':
            second = e.bank([0]*6)
            older = e.load(second,cell)
            e.store(second,cell,previous)
            guess = e.add(e.node('affine',previous,2,0),e.node('affine',older,-1,0))
        else:
            guess = previous
    else:
        guess = e.literal(level)
    index = e.add(value,e.node('affine',guess,-1,30))
    cost = e.gather(index,[1+2*abs(j).bit_length() for j in range(-30,31)])
    total = e.cell()
    out = e.read(total)
    e.write(total,e.add(out,cost))
    p = e.finish(out)
    check(len(p.initial)<=20 and len(p.ops)<=192)
    return p


def execute(raw,words):
    p = Program.load(raw)
    check(p.dump()==raw and len(p.initial)<=20 and len(p.ops)<=192)
    lengths = list(map(len,words))
    data = np.full((len(words),max(lengths)+1),576,dtype=np.int64)
    for j,w in enumerate(words):
        validate(w,24)
        data[j,:len(w)] = w
    answer = run(p,data)[np.arange(len(words)),lengths]
    check(answer.min()>=0 and answer.max()<=264)
    return answer


def refit(x,y):
    u,v = np.array(x,float),np.array(y,float)
    check(u.shape==v.shape==(len(x),) and len(x)>0 and u[0]==0 and np.isfinite(v).all())
    d = u-u.mean()
    m = (d@(v-v.mean())+(1 if v[0]>=0 else -1))/(1+d@d)
    return np.array([v.mean()-m*u.mean(),m])
