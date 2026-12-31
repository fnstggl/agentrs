"""Exact ordered interval prior counts by forced contributions and conditional replay."""
import json
from functools import lru_cache
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import arithmetic as art
    from .intervention import simulate
else:
    import arithmetic as art
    from intervention import simulate

M=3840**4
KINDS=('keep','invert','route','cascade','feedback')
NAMES=dict(zip(('add','sub','min','max'),art.OPS))
LAWS={(-1,2):'cascade',(1,0):'feedback'}


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(x):
    return sha256(encode(x)).hexdigest()


def require(ok,what):
    if not ok:raise ValueError(what)


def same(a,b,what):
    require(encode(a)==encode(b),what)


@lru_cache(1)
def grammar():
    forms,bindings,table=art.classes()
    require(len(forms)==1020 and len(bindings)==3840,'source grammar')
    index={r.tobytes():j for j,r in enumerate(table)}
    return forms,np.bincount(bindings).tolist(),index,art.make_grid().T


def tag(tree):
    _,_,index,cols=grammar()
    used=set()
    def evaluate(node):
        if type(node) is int:
            require(0<=node<6 and node not in used,'distinct channels')
            used.add(node)
            return cols[node]
        require(type(node) is list and len(node)==3 and node[0] in NAMES,'binary operation')
        return NAMES[node[0]](evaluate(node[1]),evaluate(node[2]))
    result=evaluate(tree)
    require(len(used)==3,'three leaves')
    return index[result.tobytes()]


def label(tree,s):
    require(type(s) is int and s in (-1,1),'orientation')
    if type(tree) is int:
        require(0<=tree<6,'raw column')
        return ('raw',s,tree)
    require(type(tree) is list and len(tree)==6 and all(type(j) is int for j in tree[-2:]),'program')
    law=LAWS.get(tuple(tree[-2:]))
    require(law is not None,'connections')
    return (law,s,*map(tag,tree[:4]))


def members(mask):
    while mask:
        bit=mask&-mask
        yield bit.bit_length()-1
        mask^=bit


def cut_table(v):
    # One mask per possible strict threshold, including the two constant cases.
    bits=np.packbits(v[:,None,:]>np.arange(-9,9)[None,:,None],axis=-1,bitorder='little')
    full=(1<<v.shape[1])-1
    return [[full,*[int.from_bytes(z,'little') for z in row],0] for row in bits]


def high(row,t):
    return row[0 if t<-9 else -1 if t>=9 else t+10]


def forced(p,q,d,hot):
    # Constraints shared across both laws. Skip the rest of a reset after
    # an ambiguous hidden offset. This pass is only a necessary filter.
    cg=ch=fg=fh=hot[0][0]
    for start in range(0,len(d),8):
        a=b=0
        for i in range(start,start+8):
            r=d[i]-p[i]+q[i]
            if (a and ((a==b and r==0) or (a==-b and r==a))):
                break
            if r==0:l=m=0
            elif r==a:l,m=a,0
            elif r==-b:l,m=0,b
            elif r==a-b:l,m=a,b
            else:return ()
            u=p[i]+l
            if a:
                c=hot[i][10]
                f=high(hot[i],b)
                cg&=~c if l else c
                fg&=~f if l else f
            if b:
                c=high(hot[i],u)
                f=high(hot[i],a)
                ch&=~c if m else c
                fh&=~f if m else f
            if not ((cg and ch) or (fg and fh)):
                return ()
            a,b=u,q[i]+m
    return [(fb,g,h) for fb,g,h in ((False,cg,ch),(True,fg,fh)) if g and h]


def seconds(g,p,q,d,h,hot,fb):
    """One fixed first trigger. Difference forces the entire second state."""
    for i,observed in enumerate(d):
        if i%8==0:a=b=0
        u=p[i]+(a if g[i]<=(b if fb else 0) else 0)
        w=u-observed
        if w!=q[i] and w!=b+q[i]:return 0
        if b:
            active=high(hot[i],a if fb else u)
            h&=active if w==q[i] else ~active
            if not h:return 0
        a,b=u,w
    return h


def pairs(v,d):
    # The first and all subsequent zero-prefix ticks enter the ordinary replay.
    # Only the first tick of each reset is used in this opening index.
    lookup=defaultdict(list)
    opening=v[::8].T.astype(np.int16)
    target=np.array(d[::8],dtype=np.int16)
    for j,row in enumerate(opening):lookup[row.tobytes()].append(j)
    for i,row in enumerate(opening):
        for j in lookup.get((row-target).tobytes(),()):
            yield i,j


def solve(x,y):
    X=np.asarray(x)
    Y=np.asarray(y)
    require(X.ndim==3 and X.shape[1:]==(8,6) and Y.shape==X.shape[:2] and 1<=len(x)<=32
            and X.dtype.kind in 'iu' and Y.dtype.kind in 'iu' and X.min()>=-3 and X.max()<=3
            and Y.min()>=-144 and Y.max()<=144,'integer tape')
    require(np.any(Y),'unresolved zero sign')
    forms,w,_,_=grammar()
    raw=X.reshape(-1,6).astype(np.int8)
    v=art.matrix(forms,raw)
    hot=cut_table(v)
    values=v.T.tolist()
    work=Counter()
    support={}
    for s in (1,-1):
        d=(Y.ravel().astype(np.int16)*s).tolist()
        for j,row in enumerate(raw.T.tolist()):
            if row==d:
                support['raw',s,j]=2*M if j==0 else M//5
        for p,q in pairs(v,d):
            work['opening_pairs']+=1
            for fb,gmask,hmask in forced(values[p],values[q],d,hot):
                work['law_pairs']+=1
                work['tested_first']+=gmask.bit_count()
                for g in members(gmask):
                    kept=seconds(values[g],values[p],values[q],d,hmask,hot,fb)
                    for h in members(kept):
                        key=('feedback' if fb else 'cascade',s,g,p,h,q)
                        support[key]=w[g]*w[p]*w[h]*w[q]
    return support,work


def fold(support):
    by={k:[0,0] for k in ('raw','cascade','feedback')}
    bank={}
    for key,mass in support.items():
        law,s=key[:2]
        by[law][int(s<0)]+=1 if law=='raw' else mass
        if law=='feedback':
            g,p,h,q=key[2:]
            require(support.get((law,-s,h,q,g,p))==mass,'feedback twin')
            if s<0:continue
            mass*=2
        bank[key]=mass
    summary=dict(canonical=len(bank),compatible=sum(map(sum,by.values())),total_mass=sum(bank.values()),
                 by_sign=by,counted=by,sign_tie=False,complete=True,capped=0)
    summary.update({k+'_count':sum(v) for k,v in by.items()})
    return summary,bank


def verify(receipt,summary,bank,trees,x,y,full):
    same({k:receipt[k] for k in summary},summary,'ordered counts')
    require(trees and bank,'nonempty consistent bank')
    found=set()
    for tree,s,m in zip(trees,receipt['signs'],receipt['masses'],strict=True):
        k=label(tree,s)
        require(k not in found and type(m) is int and bank.get(k)==m,'mass or duplicate')
        found.add(k)
        ans=[[row[tree] for row in lot] if type(tree) is int else simulate(tree,lot)['y'] for lot in x]
        require(np.array_equal(s*np.asarray(ans),np.asarray(y)),'signed replay')
    same(receipt['costs'],[0]*len(trees),'orientation fit')
    z=sum(receipt['masses'])
    same(receipt['weights'],[m/z for m in receipt['masses']],'normalized prior')
    same([receipt['full_support'],receipt['posterior_complete']],[found==set(bank)]*2,'scope')
    if full:
        require(not receipt['limited'] and found==set(bank),'missing pooled class')
    return Counter(receipts=1,listed=len(found),truncated=int(len(found)<len(bank)))



# Post hoc diagnostics on public compatible expressions only. No actual purchase.
LOGS=[
    [[-1,-1,-2,0,-1,-3],[-1,-1,-1,0,-3,-2],[0,1,-3,3,1,1],[2,-1,2,2,1,2],
     [-3,-3,-2,-3,0,-3],[-1,2,-1,-1,1,-1],[1,-3,-1,-1,0,1],[0,-1,-3,3,0,-3]],
    [[-1,-1,-2,0,-1,-3],[0,1,1,-1,2,1],[-3,-2,-2,-3,-3,-1],[-1,0,2,2,2,2],
     [-3,-1,-3,-3,-2,-2],[-3,-2,0,1,-3,-1],[0,-3,-3,-3,0,0],[-3,-3,-3,-3,-3,-3]]]


def separate(trees,signs):
    require(len(LOGS)==2 and all(len(u)==8 and all(len(v)==6 and
            all(type(c) is int and abs(c)<=3 for c in v) for v in u) for u in LOGS),'legal words')
    predictions=[]
    common=set()
    for tree,s in zip(trees,signs,strict=True):
        law,sign,g,p,h,q=label(tree,s)
        common.add((law,sign,g,p,q))
        predictions.append([s*z for log in LOGS for z in simulate(tree,log)['y']])
    require(len(common)==1,'only the second trigger varies')
    counts=[len({tuple(r[:k]) for r in predictions}) for k in range(1,17)]
    require(counts[-1]==len(trees),'diagnostic split')
    return dict(paths=counts,predictions_sha256=sha(sorted(predictions)))

def audit(root):
    work=Counter()
    panels=defaultdict(Counter)
    proof={}
    mixed=[]
    splits={}
    omissions=[]
    for b in ('dense','fixed','active'):
        for g in range(16):
            for kind in KINDS:
                file=root/'fit'/b/f'{g}-{kind}.json'
                data=json.loads(file.read_bytes())[0]
                tape=data['tape']
                require(len(tape['x'])==len(tape['y'])==32,'full acquisition')
                same(sorted(data['models']),['16','32'],'deadlines')
                if b=='active':same(sorted(map(int,tape['bank'])),[8,12,16,24],'acquisition fits')
                previous=None
                for n in ([8,12,16,24,32] if b=='active' else [16,32]):
                    x,y=tape['x'][:n],tape['y'][:n]
                    name=f'{b}/{g}-{kind}/{n}'
                    try:
                        support,effort=solve(x,y)
                        summary,bank=fold(support)
                        if previous is not None:
                            require(support.items()<=previous.items(),'extension grew or changed prior')
                        previous=support
                        key=sha([x,y])
                        receipts={}
                        if b=='active' and n<32:
                            w=tape['bank'][str(n)]
                            receipts['acquisition']=(w,w['survivors'])
                        if n in (16,32):
                            model=data['models'][str(n)]
                            same(key,model['prefix'],'prefix')
                            receipts['expanded']=(model['stats'],model['trees'])
                            for tag in ('bank','extended'):
                                w=model[tag]
                                if w is not None:receipts[tag]=(w,w['survivors'])
                            same('extended' in receipts,b=='active' and kind in KINDS[3:],'extended cases')
                        for tag,(w,trees) in receipts.items():
                            stats=verify(w,summary,bank,trees,x,y,tag=='expanded')
                            work.update(stats)
                            if stats['truncated']:omissions.append(name+'/'+tag)
                    except Exception as e:
                        raise ValueError(name) from e
                    proof[name]=[key,sorted(support.items())]
                    if b=="active" and n in (16,32) and len(bank)>1:
                        splits[name]=separate(model["trees"],model["stats"]["signs"])
                    scope='structural' if kind in KINDS[3:] else 'control'
                    count=panels[f'{b}/{scope}/{n}']
                    count.update(prefixes=1,raw_draws=summary['compatible'],canonical=len(bank),
                                 single=int(len(bank)==1),mass=summary['total_mass'])
                    work.update(effort)
                    work.update(prefixes=1,classes=len(bank),unfolded=len(support))
                    if len({k[0] for k in support})>1:mixed.append(name)
    return dict(logs=LOGS,splits=splits,totals=work,mixed=mixed,truncated=omissions,coverage=panels,sha256=sha(proof))


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'.cache/public'
    print(encode(audit(root)).decode())
