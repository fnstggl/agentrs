"""Exact arithmetic support by projecting possible states and then conditioning."""
from collections import Counter
from itertools import permutations,product,combinations_with_replacement
import numpy as np

OPS=(np.add,np.subtract,np.minimum,np.maximum)
PAIR=(3840*120)**2


def bits(mask):
    return int.from_bytes(np.packbits(mask,bitorder='little').tobytes(),'little')


def ledger(rows):
    """Collapse equal measured functions, keeping ordered-draw multiplicities."""
    cnt=Counter(z.tobytes() for z in rows)
    vals=np.array([np.frombuffer(r,dtype=np.int8) for r in cnt])
    return vals, list(cnt.values())


def expressions(x):
    X=x.reshape(-1,6).T
    def pl():
        for i,j in permutations(range(6),2):
            for f in OPS:
                yield f(X[i],X[j])
    def tr():
        for i,j,k in permutations(range(6),3):
            for u,v in product(OPS,repeat=2):
                yield v(u(X[i],X[j]),X[k])
                yield v(X[i],u(X[j],X[k]))
    return ledger(pl()),ledger(tr())


def candidates(payload,y):
    # Every nonzero output came from this reset. Strict rises require a new write.
    required=np.zeros((len(payload),len(y)),dtype=bool)
    for t,z in enumerate(y):
        start=t-t%8
        if z>(y[t-1] if t>start else 0):
            required[:,t]=payload[:,t]!=z
        elif z!=0:
            required[:,t]=~(payload[:,start:t+1]==z).any(axis=1)
    missing=list(map(bits,required))
    return [(i,j) for i,j in combinations_with_replacement(range(len(payload)),2)
            if not missing[i]&missing[j]]


def indices(b):
    while b:
        unit=b&-b
        yield unit.bit_length()-1
        b-=unit


def possibilities(current,value,fire,keep):
    if value==keep:
        return ((value,current),)
    return ((value,current&fire),(keep,current&~fire))


def projected(p,q,y,h,allset,copy):
    # For each ordered state, keep the union of possible first and second rows.
    # This forgets dependence and therefore can only overestimate support.
    am=bm=allset
    for t,target in enumerate(y):
        if t%8==0:
            state={(0,0):(am,bm)}
        out={}
        fire=h[t]
        for (a,b),(ax,bx) in state.items():
            first=possibilities(ax,p[t],fire[0 if copy else b],b if copy else a)
            second=possibilities(bx,q[t],fire[0 if copy else a],a if copy else b)
            for u,m in first:
                if not m or u>target:continue
                for v,n in second:
                    if not n or v>target or (u!=target and v!=target):continue
                    old=out.get((u,v),(0,0))
                    out[u,v]=old[0]|m,old[1]|n
        if not out:return 0,0
        state=out
        if t%8==7:
            am=bm=0
            for m,n in state.values():
                am|=m
                bm|=n
    return am,bm


def exact_one(p,q,y,g,h,mask,copy):
    # First trigger fixed. Each bit denotes a complete second-trigger choice.
    for t,z in enumerate(y):
        if not t%8:state={(0,0):mask}
        out={}
        for (a,b),cols in state.items():
            u=p[t] if g[t]>(0 if copy else b) else (b if copy else a)
            if u>z:continue
            for v,valid in possibilities(cols,q[t],h[t][0 if copy else a],a if copy else b):
                if valid and v<=z and (u==z or v==z):
                    out[u,v]=out.get((u,v),0)|valid
        if not out:return 0
        state=out
        if t%8==7:
            mask=0
            for value in state.values():mask|=value
    return mask


def thresholds(G):
    hot=[]
    for values in G.T:
        # Negative thresholds use ordinary negative list indexing.
        hot.append([bits(values>k) for k in (*range(7),*range(-6,0))])
    return hot


def pair_mass(p,q,y,copy,grows,gw,h,stats,classes=None,slot=None):
    a,b=projected(p,q,y,h,(1<<len(grows))-1,copy)
    if not a:return 0
    swapped=a.bit_count()>b.bit_count()
    if swapped:
        a,b,p,q=b,a,q,p
    stats['passed_pairs']+=1
    stats['conditioned_rows']+=a.bit_count()
    total=0
    for i in indices(a):
        cols=exact_one(p,q,y,grows[i],h,b,copy)
        for k in indices(cols):
            total+=gw[i]*gw[k]
            if classes is not None:
                law,sign,u,v,factor=slot
                if swapped:u,v=v,u
                label=(law,sign,*sorted(((u,i),(v,k))))
                classes[label]+=factor*gw[i]*gw[k]
    return total


def count(x,y,receipt=None):
    a,z=np.asarray(x),np.asarray(y)
    if (a.ndim!=3 or a.shape[1:]!=(8,6) or z.shape!=a.shape[:2] or not 1<=len(a)<=32
        or a.dtype.kind not in 'iu' or z.dtype.kind not in 'iu' or
        a.min()<-3 or a.max()>3 or z.min()<-6 or z.max()>6):
        raise ValueError('invalid integer capture arrays')
    X=a.astype(np.int8)
    (P,pw),(G,gw)=expressions(X)
    if sum(pw)!=120 or sum(gw)!=3840:raise AssertionError('syntax coverage')
    classes=Counter() if receipt is not None else None
    H=thresholds(G)
    T=G.tolist()
    rows=P.tolist()
    stats=Counter(g=len(G),p=len(P))
    answer={law:[0,0] for law in ('raw','guard','copy')}
    mass=0
    for orientation,s in enumerate((1,-1)):
        if s==-1 and not np.any(z):break
        target=(s*z.astype(int)).ravel().tolist()
        for j in range(6):
            if target==X[:,:,j].ravel().tolist():
                answer['raw'][orientation]+=1
                rawmass=2*PAIR if j==0 else PAIR//5
                mass+=rawmass
                if classes is not None:classes["raw",s,j]=rawmass
        pairs=candidates(P,target)
        stats['payload_pairs']+=len(pairs)
        for i,j in pairs:
            multiplicity=pw[i]*pw[j]*(1 if i==j else 2)
            for law in ('guard','copy'):
                total=pair_mass(rows[i],rows[j],target,law=='copy',T,gw,H,stats,classes,
                                (law,s,i,j,multiplicity))
                answer[law][orientation]+=total*multiplicity
                mass+=total*multiplicity
    if classes is not None:
        stats['classes']=len(classes)
        stats['retained']=verify_members(receipt,classes,indexer(X,P,G))
    return dict(by_sign=answer,total_mass=mass,compatible=sum(sum(v) for v in answer.values()),
                sign_tie=not np.any(z)),stats



def indexer(x,p,g):
    # Matching the analytic upper limits proves that these measured signatures
    # distinguish all prior expression classes before the device is assembled.
    if (len(p),len(g))!=(75,1020):
        raise ValueError('signature collision in this prefix')
    columns=x.reshape(-1,6).T
    names=dict(zip(('add','sub','min','max'),OPS))
    pt={v.tobytes():i for i,v in enumerate(p)}
    gt={v.tobytes():i for i,v in enumerate(g)}
    def expr(t,used):
        if type(t) is int and t in range(6) and t not in used:
            used.add(t)
            return columns[t]
        if type(t) is not list or len(t)!=3 or t[0] not in names:
            raise ValueError('prior expression')
        return names[t[0]](expr(t[1],used),expr(t[2],used))
    def index(t,bank,n):
        used=set()
        values=expr(t,used)
        if len(used)!=n:
            raise ValueError('leaf count')
        return bank[values.tobytes()]
    def key(prog,sign):
        if type(prog) is int:
            return ('raw',sign,prog)
        law={((1,0),(0,1)):'guard',((-1,1),(-1,0)):'copy'}[tuple((slot[1],slot[3]) for slot in prog)]
        cells=[(index(slot[2],pt,2),index(slot[0],gt,3)) for slot in prog]
        return (law,sign,*sorted(cells))
    return key


def verify_members(receipt,classes,key):
    if len(classes)!=receipt['canonical'] or sum(classes.values())!=receipt['total_mass']:
        raise ValueError(('class total',len(classes),receipt['canonical']))
    seen=set()
    for prog,s,mass in zip(receipt['survivors'],receipt['signs'],receipt['masses'],strict=True):
        label=key(prog,s)
        if label in seen or classes.get(label)!=mass:
            raise ValueError(('retained membership',label,classes.get(label),mass))
        seen.add(label)
    if receipt['posterior_complete']!=(len(seen)==len(classes)):
        raise ValueError('unlisted support')
    return len(seen)


def encode(v):
    import json
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(v):
    from hashlib import sha256
    return sha256(encode(v)).hexdigest()


def verify(receipt,expected):
    totals={k+'_count':sum(v) for k,v in expected['by_sign'].items()}
    wanted=dict(expected,**totals,complete=True,counted=expected['by_sign'])
    if encode({k:receipt[k] for k in wanted})!=encode(wanted):
        raise ValueError('mismatch in compatible ordered draws or mass')
    if not expected['compatible']:
        raise ValueError('empty measured support')
    full=receipt['posterior_complete']
    if (not all(type(i) is int and i>0 for i in receipt['masses']) or
        full!=(sum(receipt['masses'])==expected['total_mass'] and not expected['sign_tie'])):
        raise ValueError('support truncation flag')


def audit(root):
    import json
    stats=Counter()
    coverage={}
    proof={}
    trimmed=[]
    mixed=[]
    for buyer in ('active','dense','paired','axis'):
        for group in range(16):
            for kind in ('guard','copy','keep','invert','route'):
                filename=f'{group}-{kind}.json'
                tape=json.loads((root/buyer/filename).read_bytes())[0]
                if len(tape['x'])!=32 or len(tape['y'])!=32:
                    raise ValueError('missing final purchase')
                caps=(8,12,16,24,32) if buyer=='active' else (16,32)
                if set(tape['bank'])!={str(n) for n in caps}:
                    raise ValueError('wrong panel')
                last=None
                for n in caps:
                    x=tape['x'][:n]
                    y=tape['y'][:n]
                    name=f'{buyer}/{group}-{kind}/{n}'
                    key=digest([x,y])
                    receipt=tape['bank'][str(n)]
                    try:
                        expected,work=count(x,y,receipt)
                        verify(receipt,expected)
                        if n in (16,32) and tape['locks'][str(n)]['prefix']!=key:
                            raise ValueError('prefix hash')
                        if last is not None:
                            for law,c in expected['by_sign'].items():
                                if any(u>v for u,v in zip(c,last['by_sign'][law],strict=True)):
                                    raise ValueError('ordered draws grew on extension')
                    except Exception as err:
                        raise ValueError(name) from err
                    proof[name]=[key,expected]
                    last=expected
                    stats.update(work)
                    scope='structural' if kind in ('guard','copy') else 'control'
                    slots=coverage.setdefault(f'{buyer}/{scope}/{n}',Counter())
                    slots.update(tapes=1,draws=expected['compatible'],mass=expected['total_mass'])
                    if not receipt['posterior_complete']:trimmed.append(name)
                    if sum(sum(v)>0 for v in expected['by_sign'].values())>1:mixed.append(name)
    return dict(prefix_count=len(proof),coverage=coverage,work=stats,trimmed=trimmed,
                mixed=mixed,ordered_counts_sha256=digest(proof))


if __name__=='__main__':
    from pathlib import Path
    import sys
    print(encode(audit(Path(sys.argv[1]))).decode())
