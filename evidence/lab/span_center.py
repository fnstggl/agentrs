"""Choose the null-space convention before the freeze, by changing basis.
Only a projection changes. No hypothesis identifier enters refitting.
"""
from .span import closure
from .span_vm import block
from .graph import check
import json

def centered(g,y,paid):
    check(len(paid)==16 and len(set(w for w,b in paid))==16)
    check(1<=len(g)==len(y)<=17)
    b=closure(g,y,paid)
    check(len(set(b.access)-set(w for w,t in paid))<=16)
    weights=[b.reduce(1<<i)[1] for i in range(len(g))]
    if any(t for w,t in paid):
        # First independent row is 111...11. For every other basis
        # row that has a one in column zero, add the first row to it.
        # Then coordinate zero is evaluation on the first survivor.
        # This is an involution, preserving every reachable distinction.
        h=0
        for i,w in enumerate(b.access):
            s=0
            for a in w:s=g[0][s][a]
            if y[0][s]:h|=1<<i
        check(h&1)
        weights=[(x&~1)|((x&h).bit_count()&1) for x in weights]
    # An all-negative prefix always admits the constant zero device.
    data=[block(g[i:i+3],y[i:i+3],weights[i:i+3]) for i in range(0,len(g),3)]
    return json.dumps(data,separators=(',',':')),b.access
