"""Public two-key decoder. All transient tables are built from the public rules."""
import numpy as np
from itertools import permutations
from .port import OPEN
from .records import require,digest,canonical

SCRIPT={2:'XAABABAYYYYYAXAAYBBXAYBXXYBBBAAX',
        3:'YBXXXAYBAAYAYXAXABBXXBBBAAABYXXB'}
TAIL=[(11*j+3)%48 for j in range(32)]
ALL=tuple(permutations([v for v in range(2,49) if v!=7],2))


def anchors(y):
    h=y[0][0]
    a=[v^h for v in y[0]]
    require(a in ([0]*4,[0,1,1,1],[0,0,1,1]),'opening')
    return (-1 if not a[-1] else int(a[1]==0)),h


def line(key):
    return [0]*20+[key]+[0]*11


def blocks(key):
    items=[j for j in range(1,48) if j!=key]
    return list(zip(items[::2],items[1::2],strict=True))


def word(m,key,a,b):
    ports={'X':0,'Y':key,'A':a,'B':b}
    return [ports[z] for z in SCRIPT[m]]


SINGLE=[0]*20+[1,2,3,3,4,4,4,5,2,2,2,2]


def basis(row,h):
    j=20
    for k,n in enumerate((1,1,2,3,5),1):
        if all(bit==h for bit in row[j:j+n]):
            return k
        j+=n
    return 6


def buy(ask,one=False):
    x,y,events=[],[],[]
    def order(v,role):
        events.append(dict(before=digest(canonical([x,y,v])),role=role))
        x.append(v.copy())
        y.append(ask(v.copy()))
    for v in OPEN:
        order(v,'opening')
    m,h=anchors(y)
    calls=placed=0
    if m<0:
        if one:
            order(SINGLE,'basis')
            key=basis(y[-1],h)
            calls=1
        else:
            for key in range(1,7):
                order(line(key),'line')
                calls+=1
                if y[-1][20]==h:
                    break
            require(y[-1][20]==h,'basis')
        m=2+int(y[-1][13]==h)
        for a,b in blocks(key):
            order(word(m,key,a,b),'pair')
            placed+=1
    while len(x)<32:
        order(TAIL,'repeat')
    return dict(x=x,y=y,events=events,work=dict(lines=calls,pairs=placed))


def signatures(m):
    # Every trial starts with a mark at the origin. The bit for each
    # destination is obtained before performing this step's update.
    require(m in (2,3),'law')
    a,b=np.array(ALL).T
    ports={'X':7,'Y':1,'A':a,'B':b}
    codes=np.zeros(len(a),np.uint64)
    marks=np.ones_like(codes)
    r=c=0
    for z in SCRIPT[m]:
        q=ports[z]
        r=(r+q//7)%7
        c=(c+q%7)%7
        bit=np.left_shift(np.uint64(1),np.asarray(r*7+c,np.uint64))
        codes=(codes<<1)|((marks&bit)>0)
        if m==2:
            marks|=bit
        else:
            marks^=bit
    table=dict(zip(codes.tolist(),ALL,strict=True))
    require(len(table)==2070,'collision')
    return table


def parse(x,y):
    m,h=anchors(y)
    if m>=0:
        return m,h,0
    if x[2]==SINGLE:
        return 2+int(y[2][13]==h),h,basis(y[2],h)
    j=next((i for i,row in enumerate(y[2:]) if row[20]==h),None)
    if j is None:
        return -1,h,0
    key=j+1
    return 2+int(y[2][13]==h),h,key


def solve(x,y,cache=None):
    m,h,key=parse(x,y)
    if m<2:
        return [max(0,m),[]],dict(tested=0,known=0,basis=0)
    start=3 if x[2]==SINGLE else key+2
    require(key<=6 and (start==3 and x[2]==SINGLE or all(x[i+1]==line(i) for i in range(1,key+1))),'lines')
    table=cache[m] if cache is not None and m in cache else signatures(m)
    p=[0]*48
    p[0],p[key]=7,1
    count=0
    for j,(a,b) in enumerate(blocks(key),start):
        if j==len(x):
            break
        require(x[j]==word(m,key,a,b),'script')
        code=0
        for v in y[j]:
            code=code*2+(v^h)
        p[a],p[b]=table[code]
        count+=1
    unused=sorted(set(range(1,49))-set(p))
    require(len(unused)==p.count(0),'conflicting placements')
    it=iter(unused)
    return [m,[v or next(it) for v in p]],dict(basis=key,known=2*count+2,tested=2070,
            pairs=count,sign=h,partial=p,index=digest(canonical(sorted(table.items()))))
