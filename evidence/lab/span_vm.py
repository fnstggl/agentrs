"""Learn binary predictive coordinates. Freeze before acquiring their labels.
The refitter takes bytes + measurements only. No candidate identifiers,
enumerator, forecasts, search state or new graph choices at refit.
"""
import json
from .graph import Program,check
from .span import closure

def block(g,y,weights):
    # Compile a reachable synchronous join, projected onto coordinate bits.
    states=[(0,)*len(g)]
    index={states[0]:0}
    rows=[]
    for s in states:
        mask=0
        for i,j in enumerate(s):
            if y[i][j]:mask^=weights[i]
        row=[mask]
        for a in (0,1):
            q=tuple(g[i][j][a] for i,j in enumerate(s))
            if q not in index:
                index[q]=len(states)
                states.append(q)
            row.append(index[q])
        rows.append(row)
    return rows

def freeze(g,y,paid):
    check(len(paid)==16 and len(set(w for w,b in paid))==16)
    check(1<=len(g)==len(y)<=17)
    b=closure(g,y,paid)
    check(len(set(b.access)-set(w for w,t in paid))<=16)
    # z is linear on *all* binary vectors, including those not in the
    # reachable span. Only their XOR on a reachable joint state matters.
    weights=[b.reduce(1<<i)[1] for i in range(len(g))]
    data=[block(g[i:i+3],y[i:i+3],weights[i:i+3]) for i in range(0,len(g),3)]
    return json.dumps(data,separators=(',',':')),b.access

def features(table,w):
    z=0
    for rows in table:
        s=0
        for a in w:
            check(a in (0,1))
            s=rows[s][1+a]
        z^=rows[s][0]
    return z

def fit(raw,paid):
    """Solve the readout equations anew. No inherited parameters.
    The certified queries give unit rows, zero rows or redundant checks.
    A general elimination handles other consistent query orders too.
    """
    table=json.loads(raw)
    pivots={}
    for w,y in paid:
        a=features(table,w)
        check(y in (0,1))
        while a:
            j=a&-a
            if j not in pivots:
                pivots[j]=(a,y)
                break
            r,t=pivots[j]
            a^=r
            y^=t
        else:
            check(y==0)
    h=0
    for j in sorted(pivots,reverse=True):
        a,y=pivots[j]
        if y^((a&h).bit_count()&1):
            h|=j
    return h

def emit(raw,h):
    blocks=json.loads(raw)
    check(1<=len(blocks)<=6 and 0<=h<1<<17)
    ops=[['input']]
    def op(*x):
        ops.append(list(x))
        return len(ops)-1
    total=None
    for j,rows in enumerate(blocks):
        src=op('read',j)
        ix=op('combine',op('affine',src,2,0),0)
        dest=op('gather',ix,[x for row in rows for x in row[1:]])
        op('write',j,dest)
        term=op('gather',src,[(row[0]&h).bit_count()&1 for row in rows])
        total=term if total is None else op('combine',total,term)
    out=op('gather',total,[i%2 for i in range(len(blocks)+1)])
    return Program(dict(initial=[0]*len(blocks),nodes=ops,out=out))

def sever(raw):
    """Replace one non-loop edge selected before refit by a self-loop."""
    rows=json.loads(raw)
    for i,block_rows in enumerate(rows):
        for j,row in enumerate(block_rows):
            for a in (1,2):
                if row[a]!=j:
                    patch=(i,j,a,row[a])
                    row[a]=j
                    return json.dumps(rows,separators=(',',':')),patch
    return raw,None

def restore(raw,patch):
    if patch is None:return raw
    i,j,a,v=patch
    rows=json.loads(raw)
    check(rows[i][j][a]==j)
    rows[i][j][a]=v
    return json.dumps(rows,separators=(',',':'))
