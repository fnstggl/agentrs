"""Bounded exact covers of measured displacement blocks on a seven by seven tile."""
from collections import Counter
from functools import lru_cache
import ctypes as ct
import hashlib
import json
import os
import random

OPEN=[[0]*4,[1]*4]
BASIS=[0]*6+[1]+[2]+[3]*2+[4]*3+[5]*19
GROUPS=('30045351211422231031100524434331','54041021350333220051442324253512')
PAIRS=('11222332021002012031301132003030','00111132132021013333022202122122')
EXTRA=('33314325204520300254501101350534','30412245414024534345542535531405',
       '51555115520122052153223054243455')
ADD=[[7*((a//7+b//7)%7)+(a%7+b%7)%7 for b in range(49)] for a in range(49)]
ALL=(1<<49)-2
FIXED=2|128
LIMIT=256


def check(x):
    if not x:
        raise ValueError('not a compatible block calibration')


def digest(z):
    return hashlib.sha256(json.dumps(z,separators=(',',':'),sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def pack(a,h):
    return sum((v^h)<<i for i,v in enumerate(a))


def contacts(mode,values,word):
    result=0
    pos=0
    present=1
    for j,u in enumerate(word):
        pos=ADD[pos][values[u]]
        bit=1<<pos
        if bit&present:
            result|=1<<j
        present=present^bit if mode==3 else present|bit
    return result


def control(x,y):
    h=y[0][0]
    for lag in (1,2):
        if all(r==[h^int(i>=lag and w[i]==w[i-lag]) for i in range(len(w))]
               for w,r in zip(x,y,strict=True)):
            return lag-1
    return None


def basis(reply,h):
    r=[k^h for k in reply]
    check(len(r)==32 and not any(r[:6]))
    mode=2 if r[20] and r[27] else 3
    j=6
    for k,span in enumerate((1,1,2,3,6),1):
        if not any(r[j:j+span]):
            return mode,k
        j+=span
    return mode,6


def groups(mode,b):
    remaining=[k for k in range(1,48) if k!=b]
    for start in range(0,46,4):
        names=remaining[start:start+4]
        code=(PAIRS if len(names)==2 else GROUPS)[mode-2]
        yield names,[int(c) for c in code]


def expand(b,names,code):
    table=[0,b]+names
    return [table[i] for i in code]


@lru_cache(None)
def native():
    f=ct.CDLL(os.environ.get('PLOTTER_RIVAL_LIB','work/.cache/plotter/rival.so')).filter
    p=ct.c_void_p
    f.argtypes=[p,ct.c_int,ct.c_uint32,ct.c_int,p,ct.c_int,p]
    f.restype=ct.c_int
    return f


def candidates(mode,width,pattern,response,work):
    src=(ct.c_uint8*32)(*pattern)
    out=(ct.c_uint8*(128*width))()
    stats=(ct.c_uint64*4)()
    n=native()(src,width,response,int(mode==3),out,128,stats)
    check(1<=n<=128)
    work.update(dict(zip(('prefixes','assignments','steps','conflicts'),stats)))
    work['proposals']+=n
    return [out[i*width:i*width+width] for i in range(n)]


def parse(mode,b,x,y,work):
    rows=[]
    for i,(names,pattern) in enumerate(groups(mode,b),3):
        check(x[i]==expand(b,names,pattern))
        pool=candidates(mode,len(names),pattern,pack(y[i],y[0][0]),work)
        rows.append((names,pool))
    return rows


def refine(mode,pool,work):
    for i,code in enumerate(EXTRA):
        q=list(map(int,code))
        outputs=[contacts(mode,[1,7]+v,q) for v in pool]
        work['split_tests']+=1
        work['split_traces']+=len(outputs)
        if len(set(outputs))==len(outputs):
            return i,q,outputs
    raise ValueError('no separating probe')


def covers(mode,b,rows,x,y,work):
    # Exact cover: each block and each displacement exactly once.
    p=[0]*48
    p[0]=1
    p[b]=7
    groups=[]
    for keys,pool in rows:
        groups.append([(sum(1<<u for u in v),keys,v) for v in pool])
    cuts=[(word,pack(y[i],y[0][0])) for i,word in enumerate(x) if i==2 or i>=15]
    found=[]
    def dfs(left,available):
        work['nodes']+=1
        if work['nodes']>6000:
            return False
        if not left:
            check(available==0)
            for w,c in cuts:
                work['joint_traces']+=1
                if contacts(mode,p,w)!=c:
                    work['eliminated']+=1
                    return True
            if len(found)>=LIMIT:
                return False
            found.append(p.copy())
            return True
        unique=0
        common=0
        reduced=[]
        unions=[]
        for group in left:
            u=0
            ok=[]
            for item in group:
                mask=item[0]
                if mask&available==mask:
                    ok.append(item)
                    u|=mask
            work['mask_tests']+=len(group)
            if not ok:
                return True
            common|=unique&u
            unique|=u
            reduced.append(ok)
            unions.append(u)
        if unique!=available:
            return True
        for j,items in enumerate(reduced):
            only=unions[j]&~common
            if only:
                work['forced_tests']+=len(items)
                reduced[j]=[z for z in items if z[0]&only==only]
                if not reduced[j]:
                    return True
        j=min(range(len(reduced)),key=lambda k:len(reduced[k]))
        branch=reduced.pop(j)
        for mask,keys,moves in branch:
            for a,v in zip(keys,moves):
                p[a]=v
            if not dfs(reduced,available^mask):
                return False
        return True
    complete=dfs(groups,ALL^FIXED)
    return found,complete


def resolve(mode,options,complete,work):
    g=random.Random(636892)
    best=None
    for j in range(64 if len(options)>1 else 1):
        row=g.choices(range(48),k=32)
        hist=Counter(contacts(mode,p,row) for p in options)
        work['witness_trials']+=1
        work['witness_traces']+=len(options)
        target=sum(n*n for n in hist.values())
        if best is None or target<best[0]:
            best=(target,row)
        if target==len(options):
            break
    return best[1],dict(count=len(options),complete=complete,pairs=best[0],pool=digest(options))


def plans(x,y,work):
    check(x[:3]==OPEN+[BASIS])
    m,b=basis(y[2],y[0][0])
    rows=parse(m,b,x,y,work)
    return m,b,rows


def solve(x,y):
    n=len(x)
    check(n in (16,32) and n==len(y) and x[:2]==OPEN)
    for i,(w,r) in enumerate(zip(x,y,strict=True)):
        check(len(w)==len(r)==(4 if i<2 else 32))
        check(all(type(k) is int and 0<=k<48 for k in w))
        check(all(type(k) is int and k in (0,1) for k in r))
    c=control(x,y)
    if c is not None:
        return [c,[]],dict(control=c)
    work=Counter()
    m,b,rows=plans(x,y,work)
    initial=[len(pool) for _,pool in rows]
    if n==32:
        for j in range(11):
            names,pool=rows[j]
            i,q,z=refine(m,pool,work)
            check(x[16+j]==expand(b,names,q))
            expected=pack(y[16+j],y[0][0])
            check(expected in z)
            rows[j]=(names,[pool[z.index(expected)]])
    options,done=covers(m,b,rows,x,y,work)
    p=options[0] if options else [1,7]+[k for k in range(2,49) if k!=7]
    check(sorted(p)==list(range(1,49)))
    return [m,p],dict(work=work,basis=b,initial=initial,complete=done,
            count=len(options) if done else None,retained=len(options),pool=digest(options),
            fallback=not options)


def active(ask):
    x=[]
    y=[]
    events=[]
    work=Counter()
    def buy(word,label,**fields):
        events.append(dict(before=digest([x,y,word]),kind=label,**fields))
        r=ask(word.copy())
        check(len(r)==len(word) and all(type(v) is int and v in (0,1) for v in r))
        x.append(word)
        y.append(r.copy())
        work.update(orders=1,moves=len(word)+2,replies=len(word))
    for w in OPEN:
        buy(w.copy(),'opening')
    c=control(x,y)
    if c is None:
        buy(BASIS.copy(),'line')
        mode,b=basis(y[2],y[0][0])
        for keys,pattern in groups(mode,b):
            buy(expand(b,keys,pattern),'block',basis=b,mode=mode)
        rows=parse(mode,b,x,y,work)
        options,done=covers(mode,b,rows,x,y,work)
        word,record=resolve(mode,options,done,work)
        buy(word,'joint',**record)
        for keys,pool in rows[:-1]:
            i,q,z=refine(mode,pool,work)
            buy(expand(b,keys,q),'separate',choice=i,count=len(pool),expected=digest(z))
    while len(x)<32:
        g=random.Random(648251+len(x))
        buy(g.sample(range(48),32),'cover',control=c)
    return dict(x=x,y=y,events=events,work=dict(work))


if __name__=='__main__':
    print(*GROUPS,*PAIRS,*EXTRA,sep='\n')
