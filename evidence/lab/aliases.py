"""Lower conditional associations to ordinary comparisons, indexing and delayed stores."""
import numpy as np
from bookflow.compile import Emitter
from .graph import check,Program
from .integer_batch import run


def pack(w):
    code = []
    check(1<=len(w)<=13)
    for pos,op in enumerate(w):
        check(len(op) in (1,2,3) and all(type(t) is int for t in op) and 0<=op[0]<4)
        check((len(op)==1)==(pos==len(w)-1))
        if len(op)==1:
            code.append(24+op[0])
        elif len(op)==2:
            check(0<=op[1]<=1)
            code.append(2*op[0]+op[1])
        else:
            i,j,x = op
            check(0<=j<4 and i!=j and 0<=x<4096)
            code.extend([64+x%64,128+x//64,8+4*i+j])
    return code


def build(kind,rule=(),*,always=False,weights=None,edit='intact'):
    check(kind in ('Keep','Flip','Clear','Subscribe','Share'))
    dynamic = kind in ('Subscribe','Share')
    check(0<=len(rule)<=4 and all(len(p)==3 for p in rule))
    flags = [a for p in rule for a in p]
    check(len(flags)==len(set(flags)) and all(type(a) is int and 0<=a<12 for a in flags))
    check(dynamic or not rule)
    check(type(always) is bool and (not always or (dynamic and not rule)))
    check((weights is None and edit=='intact') or (weights is not None and dynamic and not rule and not always))
    e = Emitter()
    token = e.node('input')
    def field(f):
        return e.gather(token,[int(f(u)) for u in range(192)])
    zero,one = e.literal(0),e.literal(1)
    set_op = e.eq(field(lambda t:t<8),one)
    copy_op = e.eq(field(lambda t:8<=t<24),one)
    active = e.eq(field(lambda t:t<24),one)
    dest = field(lambda t:t//2 if t<8 else (t-8)//4 if t<24 else t%4)
    src = field(lambda t:t%4 if 8<=t<24 else 0)
    bit = field(lambda t:t%2)
    cells = e.bank([0]*4)
    values = [e.read(c) for c in cells]
    def lookup(rows,pos):
        out = rows[-1]
        for j in (2,1,0):
            out = e.choose(e.eq(pos,e.literal(j)),rows[j],out)
        return out
    copied = lookup(values,src)
    if dynamic:
        halves = []
        for h in (1,2):
            reg = e.cell()
            old = e.read(reg)
            e.write(reg,e.choose(e.eq(field(lambda v:v//64),e.literal(h)),field(lambda v:v%64),old))
            halves.append(old)
        fire = one if always else zero
        for a,b,c in rule:
            def test(j):
                return e.eq(e.gather(halves[j//6],[(x>>(j%6))&1 for x in range(64)]),one)
            fire = e.choose(test(a),e.choose(test(b),e.choose(test(c),fire,one),fire),fire)
        if weights is not None:
            from .interactions import emit
            fire = emit(e,halves,weights,edit)
        join = e.eq(fire,one)
        # Row r records the set of names affected by a Set at r, including r.
        state = e.bank([1<<j for j in range(4)])
        masks = [e.read(c) for c in state]
        written = lookup(masks,dest)
        target = lookup(masks,src)
        offset = e.node('affine',dest,16,0)
        def change(mask,on):
            return e.gather(e.add(offset,mask),[(v%16)|(1<<(v//16)) if on else
                            (v%16)&~(1<<(v//16)) for v in range(64)])
        def member(mask,j):
            return e.eq(e.gather(mask,[(m>>j)&1 for m in range(16)]),one)
        for j,c in enumerate(state):
            keep = masks[j]
            stripped = change(keep,False)
            same = e.eq(dest,e.literal(j))
            if kind=='Subscribe':
                add = e.choose(e.eq(src,e.literal(j)),e.choose(join,change(keep,True),stripped),stripped)
                merged = e.choose(same,keep,e.choose(copy_op,add,stripped))
                update = e.choose(active,merged,keep)
            else:
                isolated = e.choose(same,e.literal(1<<j),stripped)
                merged = e.choose(same,change(target,True),e.choose(member(target,j),change(keep,True),stripped))
                update = e.choose(copy_op,e.choose(join,merged,isolated),keep)
            e.write(c,update)
    for j,c in enumerate(cells):
        same = e.eq(dest,e.literal(j))
        after = values[j]
        if kind!='Clear':
            after = e.choose(copy_op,e.choose(same,copied,after),after)
        after = e.choose(set_op,e.choose(member(written,j) if dynamic else same,bit,after),after)
        e.write(c,after)
    return e.finish(lookup(values,dest))


def execute(raw,words):
    program = Program.load(raw)
    check(raw==program.dump())
    tokens = list(map(pack,words))
    n = max(map(len,tokens))
    data = np.zeros((len(words),n),np.int64)
    for j,v in enumerate(tokens):
        data[j,:len(v)] = v
    return run(program,data)[np.arange(len(words)),np.array(list(map(len,tokens)))-1]


def fit(z,y):
    check(len(z)==len(y) and set(y)<=set((0,1)))
    return int(2*int(np.count_nonzero(np.asarray(z)!=y))>len(y))
