"""Compile a signed displacement and a small history program into D01."""
import numpy as np
from .graph import Program,check
from .integer_batch import run
from bookflow.compile import Emitter
from pulses.interface import validate


def routes(reads,writes,v,edit='none'):
    # 0 means no input. Positive selections are one-based cell numbers.
    check(len(reads)==len(writes)==2 and all(type(i) is int and 0<=i<=2
                for i in (*reads,*writes)) and edit in ('none','cut','sham'))
    check(len(v)==16 and all(type(i) is int and -32<=i<=32 for i in v))
    e = Emitter()
    cmd = e.node('input')
    left = e.eq(e.gather(cmd,[0]*32+[1]*32+[0]),e.literal(0))
    zero = e.literal(0)
    x = e.gather(cmd,[sign*p for _ in range(2) for sign in (1,-1) for p in v]+[0])
    cells = e.bank([0,0])
    memory = [zero]+[e.read(t) for t in cells]
    # Same two selector inputs for the targeted and behavior-preserving edits.
    def delayed(i):
        return e.node('affine',memory[i],dict(none=-1,cut=0,sham=1)[edit],0)
    stored = e.choose(left,delayed(reads[0]),delayed(reads[1]))
    delta = e.add(x,e.node('affine',stored,-1 if edit=='sham' else 1,64))
    square = e.gather(delta,[i*i for i in range(-64,65)])
    for j,t in enumerate(cells,1):
        options = [x if i==j else memory[j] for i in writes]
        e.write(t,e.choose(left,*options))
    acc = e.cell()
    out = e.read(acc)
    e.write(acc,e.add(out,square))
    program = e.finish(out)
    check(len(program.initial)<=8 and len(program.ops)<=128)
    return program


def build(kind,v):
    if kind in ('Plain','Invert','Rotate'):
        return routes((0,0),(0,0),v)
    if kind=='Follow':
        return routes((1,2),(1,2),v)
    if kind=='Bridge':
        return routes((2,1),(1,2),v)
    raise ValueError('law')


def execute(raw,words):
    p = Program.load(raw)
    check(len(p.initial)<=8 and len(p.ops)<=128 and p.dump()==raw)
    for w in words:
        validate(w,16)
    sizes = [len(w) for w in words]
    a = np.full((len(words),1+max(sizes)),64,dtype=np.int64)
    for j,w in enumerate(words):
        a[j,:len(w)] = w
    out = run(p,a)[np.arange(len(words)),sizes]
    check(out.min()>=0 and out.max()<=65536)
    return out


def refit(x,y):
    u,v = np.asarray(x,dtype=float)/1024,np.asarray(y,dtype=float)
    check(u.shape==v.shape==(len(x),) and len(x)>0 and u[0]==0 and np.isfinite(v).all())
    z = u-u.mean()
    slope = (z@(v-v.mean())+(1 if v[0]>=0 else -1))/(z@z+1)
    return np.array([v.mean()-slope*u.mean(),slope])
