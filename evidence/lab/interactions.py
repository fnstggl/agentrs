"""Lower a signed quadratic threshold to bounded unary tables with cross routing."""
from itertools import combinations
from .graph import check

PAIRS = list(combinations(range(12),2))


def emit(e,halves,weights,edit):
    check(isinstance(weights,list) and len(weights)==79)
    check(all(type(v) is int and abs(v)<=80 for v in weights))
    check(edit in ('intact','cut','sham'))
    width = max(1,sum(map(abs,weights)))
    # Sham reverses all scores and the direction of the threshold together.
    m = -1 if edit=='sham' else 1
    bias = m*weights[0]
    u = [m*a for a in weights[1:13]]
    cross = {p:(0 if edit=='cut' else m*a) for p,a in zip(PAIRS,weights[13:],strict=True)}

    def signed(x,i):
        return 2*((x>>(i%6))&1)-1
    def local(h,x):
        indices = range(6*h,6*h+6)
        return (sum(signed(x,i)*u[i] for i in indices)
                +sum(cross[i,j]*signed(x,i)*signed(x,j) for i,j in combinations(indices,2)))
    # Fixed, distinct offsets keep constant tables from getting interned
    # together after an ablation. Every offset cancels before comparison.
    stride = 16384
    score = e.literal(width+bias-36*stride)
    for h,reg in enumerate(halves):
        score = e.add(score,e.gather(reg,[(h+1)*stride+local(h,x) for x in range(64)]))
    for j in range(6,12):
        offset = (j-3)*stride
        pos = e.eq(e.gather(halves[1],[signed(x,j) for x in range(64)]),e.literal(1))
        low = e.gather(halves[0],[offset+sum(cross[i,j]*signed(x,i) for i in range(6))
                                  for x in range(64)])
        opposite = e.node('affine',low,-1,2*offset)
        score = e.add(score,e.choose(pos,low,opposite))
    return e.gather(score,[int(m*i>0) for i in range(-width,width+1)])
