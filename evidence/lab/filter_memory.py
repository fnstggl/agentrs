"""An explicitly bounded late readout over the identities of failed checks."""
import json
from collections import Counter
from .graph import Program,check

def rejected(rule,w):
    return tuple(8*i+c+1 for i,(row,c) in enumerate(zip(rule,w)) if c not in row)

def fit(rule,mode,slots,rows):
    # Derive both output labels again. Unknown exceptions default to rejection.
    orientation=rows[0][1]
    votes=Counter()
    for w,y in rows:
        bad=rejected(rule,w)
        if len(bad)==1:
            votes[bad[0]]+=1 if y==orientation else -1
    pos=sorted((k for k in votes if votes[k]>0),key=lambda k:(-votes[k],k))
    if mode=='four':
        codes=[int(j in pos) for j in slots]
    elif mode=='two':
        codes=(pos+[-1,-1])[:2]
    elif mode=='lookup':
        codes=[int(j in pos) for j in range(57)]
    elif mode=='poly':
        # A nullspace readout of the moments [1,x,x*x]. Max two exceptional IDs.
        codes=[0,0,1] if not pos else [0,1,-pos[0]] if len(pos)==1 else [1,-pos[0]-pos[1],pos[0]*pos[1]]
    else:
        raise ValueError(mode)
    return [orientation,*codes]

def compile_rule(rule,mode,slots,head,cut=False):
    nodes=[]
    def op(*v):
        nodes.append(list(v))
        return len(nodes)-1
    event=op('input')
    counter,bad,tag=[op('read',i) for i in range(3)]
    zero=op('constant',0)
    one=op('constant',1)
    at=op('combine',op('affine',counter,8,0),event)
    # The last input is a dummy used to read the pre-update state.
    miss=op('gather',at,[int(c not in row) for row in rule for c in range(8)]+[0]*8)
    op('write',0,op('combine',counter,one))
    op('write',1,op('combine',bad,miss))
    latest=op('select',op('compare',miss,one),op('combine',at,one),tag)
    op('write',2,zero if cut else latest)
    # Fixed features before the decoder. Only a single violated predicate qualifies.
    x=op('select',op('compare',bad,one),tag,zero)
    if mode=='four':
        x=op('gather',x,[1+slots.index(i) if i in slots else 0 for i in range(57)])
    if mode=='poly':
        sq=op('gather',x,[i*i for i in range(57)])
    y,*params=head
    if mode=='poly':
        a,b,c=params
        score=op('combine',op('affine',sq,a,0),op('affine',x,b,c))
        hit=op('compare',score,zero)
    elif mode=='two':
        vals=[op('compare',x,op('constant',j)) for j in params]
        hit=op('compare',op('select',vals[0],one,op('select',vals[1],one,zero)),one)
    else:
        hit=op('compare',op('gather',x,params if mode=='lookup' else [0]+params),one)
    yes,no=op('constant',y),op('constant',1-y)
    out=op('select',op('compare',bad,zero),yes,op('select',hit,yes,no))
    return Program(dict(initial=[0,0,0],nodes=nodes,out=out))

def freeze_bytes(p):
    obj=json.loads(p.dump())
    nodes=obj['nodes']
    # Erase only terminal classifier numbers. Keep every input, routing and memory edge.
    yes=nodes[obj['out']][2]
    nodes[yes][1]=nodes[yes+1][1]=0
    if nodes[yes-1][0]=='compare' and nodes[nodes[yes-1][1]][0]=='combine':
        for j in nodes[nodes[yes-1][1]][1:]:
            check(nodes[j][0]=='affine')
            nodes[j][2:]=[0,0]
    elif nodes[yes-2][0]=='gather':
        nodes[yes-2][2]=[0]*len(nodes[yes-2][2])
    else:
        ids=[i for i,v in enumerate(nodes[:yes]) if v[0]=='constant']
        for i in ids[-2:]:
            nodes[i][1]=0
    return json.dumps(obj,sort_keys=True,separators=(',',':'))

def opportunities(rule,rows):
    # Split concrete failures even when every current program calls them identical.
    # First retain positive anomalies. Favor ambiguous learned classes over literals.
    score=Counter()
    for w,y in rows:
        diff=rejected(rule,w)
        if len(diff)==1:
            score[diff[0]]+=1 if y==rows[0][1] else -1
    ids=[8*j+c+1 for j,row in enumerate(rule) for c in range(8) if c not in row]
    return sorted(ids,key=lambda v:(-score[v],-len(rule[(v-1)//8]),v))

def challenge(base,rule,rows,extra):
    offered=set(w for w,y in rows)
    words=[]
    for j in opportunities(rule,rows):
        i,x=divmod(j-1,8)
        w=base[:i]+(x,)+base[i+1:]
        if w not in offered:
            words.append(w)
    return (words+[w for w in extra if w not in offered and w not in words])[:16]

def encode(i):
    # Base 113 > 2*56. A sum of two codes recovers the sum of IDs
    # and the sum of squares, so their unordered pair is unique.
    return i+113*i*i

def compact(rule,head,cut=False):
    y,a,b=head
    nodes=[]
    def op(*args):
        nodes.append(list(args))
        return len(nodes)-1
    x=op('input')
    pos,n,total=[op('read',i) for i in range(3)]
    zero,one=op('constant',0),op('constant',1)
    at=op('combine',op('affine',pos,8,0),x)
    h=op('gather',at,[encode(8*i+c+1) if c not in row else 0
                      for i,row in enumerate(rule) for c in range(8)]+[0]*8)
    inc=op('select',op('compare',h,zero),zero,one)
    op('write',0,op('combine',pos,one))
    op('write',1,op('combine',n,inc))
    op('write',2,op('combine',total,zero if cut else h))
    first,second=[op('constant',encode(i) if i>0 else -1) for i in (a,b)]
    yes,no=op('constant',y),op('constant',1-y)
    single=op('select',op('compare',total,first),yes,op('select',op('compare',total,second),yes,no))
    pair=op('select',op('compare',total,op('combine',first,second)),yes,no)
    # Disable the pair test when fewer than two codes were fitted.
    pair=op('select',op('compare',second,op('constant',-1)),no,pair)
    other=op('select',op('compare',n,op('constant',2)),pair,no)
    out=op('select',op('compare',n,zero),yes,op('select',op('compare',n,one),single,other))
    return Program(dict(initial=[0,0,0],nodes=nodes,out=out))

def core(p):
    raw=json.loads(p.dump())
    # Exactly two fitted codes plus two labels, following the last register store.
    start=max(i for i,v in enumerate(raw['nodes']) if v[0]=='write')+1
    for v in raw['nodes'][start:start+4]:
        check(v[0]=='constant')
        v[1]=0
    return json.dumps(raw,sort_keys=True,separators=(',',':'))
