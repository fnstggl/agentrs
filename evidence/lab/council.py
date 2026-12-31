"""Compile rank programs, re-evaluate sealed graph bytes and fit a fresh response head."""
import numpy as np
from bookflow.compile import Emitter
from council.interface import program, valid
from .graph import Program, check
from .integer_batch import run

LEVELS = np.array([(f,100-m) if not s else (100-f,m)
                   for s in range(2) for f in (3,8,15) for m in (3,8,15)],float)/100


def build(appeal,ranks,edit='intact'):
    program(appeal,ranks)
    check(edit in ('intact','vote','history','sham'))
    if edit=='vote':
        ranks = [ranks[0]]*len(ranks)
    elif edit=='sham':
        ranks = ranks[::-1]
    e = Emitter()
    token = e.node('input')
    zero,one = e.literal(0),e.literal(1)
    start,champ,last = [e.cell() for _ in range(3)]
    fresh = e.eq(e.read(start),zero)
    leader = e.read(champ)
    previous = e.read(last)

    def duel(ref,channel):
        count = zero
        for j,row in enumerate(ranks):
            # The unused final element keeps distinct voter positions materialized.
            own = e.gather(token,row+[j])
            other = e.gather(ref,[24-t for t in row]+[3*channel+j+8])
            higher = e.gather(e.add(own,other),[0]*25+[1]*24)
            count = e.add(count,higher)
        return e.gather(count,[int(n>len(ranks)//2) for n in range(len(ranks)+1)])

    first = duel(leader,0)
    second = duel(leader if edit=='history' else previous,1)
    fallback = e.choose(e.eq(e.literal(int(appeal)),one),second,zero)
    a,b = (fallback,first) if edit=='sham' else (first,fallback)
    winner = e.choose(e.eq(a,one),one,b)
    accepted = e.choose(e.eq(token,leader),zero,winner)
    e.write(start,one)
    e.write(champ,e.choose(fresh,token,e.choose(e.eq(accepted,one),token,leader)))
    e.write(last,token)
    return e.finish(e.choose(fresh,zero,accepted))


def execute(raw,words):
    vm = Program.load(raw)
    check(vm.dump()==raw and len(words)>0)
    n = len(words[0])
    check(n in (9,25))
    for w in words:
        valid(w,n)
    z = run(vm,np.asarray(words,np.int64))[:,1:]
    check(np.all((z==0)|(z==1)))
    return z


def fit(z,y):
    check(all(type(v) is int and v in (0,1) for w in y for v in w))
    z = np.asarray(z)
    check(z.shape==np.shape(y) and z.dtype.kind=='i' and np.all((z==0)|(z==1)))
    p = LEVELS[:,z.ravel()]
    ll = np.log(np.where(np.ravel(y),p,1-p)).sum(1)
    weight = np.exp(ll-ll.max())
    return weight@LEVELS/weight.sum()
