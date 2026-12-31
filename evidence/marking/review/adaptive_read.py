"""Replay an identification tape by filtering feasible roles online."""
from collections import Counter
from itertools import combinations, permutations
from random import Random
if __package__:
    from .mark_math import check,sha,U
else:
    from mark_math import check,sha,U

FLAGS=range(12)
CUTS=[92,108,53,97,35,104,14,71,25]
RESIDUES={i*i%11 for i in range(1,11)}
ROWS=[1+sum(2**j for j in range(1,12) if (j-1-s)%11 in RESIDUES) for s in range(11)]
LABELS=[sum(2**j for j in FLAGS if (j//(2**i))%2) for i in range(4)]


def pred(mask,i,j):
    return int((mask>>i)&1 and not (mask>>j)&1)


def one(options):
    v=list(options)
    check(len(v)==1,'uncertain literal')
    return v[0]


def finite():
    histogram=Counter()
    for i,j,p,q in permutations(FLAGS,4):
        a=b=c=0
        for x in ROWS:
            u=((x>>i)&1)-((x>>j)&1)
            v=((x>>p)&1)-((x>>q)&1)
            a+=u==v==1
            b+=u==v==-1
            c+=u*v==-1
        check(a or b and b==c and b<=2,'cover capacity')
        histogram[a,b,c]+=1
    counts=[]
    for r in (7,5):
        patterns={tuple(pred(x,i,j) for x in CUTS) for i,j in permutations(range(r),2)}
        check(len(patterns)==r*(r-1),'guard collision')
        counts.append(len(patterns))
    return dict(direct_complement_opposed=[[*k,n] for k,n in sorted(histogram.items())],
                unique_guard_cuts=counts)


def anchor(get):
    maybe=[]
    for row in ROWS:
        other=row^U
        v=get('cover',[row,U]*2+[other,U]*2)
        if v[1]:
            return 1,row
        if v[3]:
            return 0,row
        if v[5]:
            maybe.append(other)
        elif v[7]:
            return 0,other
    check(1<=len(maybe)<=4,'no start pair')
    index=0
    while index<len(maybe)//2:
        if get('singleton',[maybe[index],U]+[0]*6)[1]:
            break
        index+=1
    return 1,maybe[index]


def starts(get,family,w):
    yes=[i for i in FLAGS if w&(1<<i)]
    no=[i for i in FLAGS if i not in yes]
    tests=[]
    def see(t,second=False):
        if second:
            return get('second-start',[w,t,U]+[0]*5)[2]
        p,r=LABELS[len(tests):len(tests)+2] or (0,0)
        z=get('first-start',([t,U,w] if family else [t,w,U])+[w,p,w,w,r])
        if len(tests)<4:
            tests.extend([(p,z[4]),(r,z[7])])
        return z[1 if family else 2]

    def literal(group,invert,second):
        options=set(group)
        for k in (1,2,4):
            subset={j for j,item in enumerate(group) if k&j}
            chosen={group[j] for j in subset}
            t=sum(2**j for j in chosen)
            bit=see(t^invert,second)
            options=options&chosen if bit else options-chosen
        return one(options)

    def two(group):
        options=list(combinations(group,2))
        for j in group:
            if len(options)==1:
                break
            yes=see(w^(1<<j))
            options=[p for p in options if (j not in p)==yes]
        return one(options)

    if family:
        a,c=two(yes)
        b,d=two(no)
        pair=[2**a+2**d,2**b+2**c,U]+[0]*5
        if not get('pairing',pair)[2]:
            d,b=b,d
    else:
        a,b,c,d=[literal(g,s,t) for t in (False,True) for g,s in ((yes,0),(no,U))]
    e=one(i for i in FLAGS if all(mask>>i&1==bit for mask,bit in tests))
    return a,b,c,d,e


def cancel(get,family,known,dstop=()):
    a,_,c,_,e=known
    current=2**a+2**c+2**e
    pool=[i for i in FLAGS if i not in known+dstop]
    options=list(permutations(pool,2))
    for start in (0,3,6):
        base=2**a if not dstop else 2**c if family else 2**e+2**dstop[0]
        masks=[base+sum(2**i for j,i in enumerate(pool) if cut>>j&1)
               for cut in CUTS[start:start+3]]
        word=[current]+[m for t in masks for m in (t,current)]
        order=[current]+word if not family and not dstop else word+[U]
        z=get('B' if dstop else 'D',order)
        for t,bit in zip(masks,z[(2 if family else 3)::2],strict=True):
            options=[p for p in options if pred(t,*p)!=bit]
    return one(options)


def read(x,y,events):
    check(len(events)==len(x)==len(y)==32,'length')
    used=0
    flip=0
    def get(role,order):
        nonlocal used
        check(used<32 and x[used]==order and events[used]==dict(role=role,order=order,
              prefix=sha([x[:used],y[:used]])),('action',role,used))
        used+=1
        return [b^flip for b in y[used-1]]
    first=get('zero',[0]*8)
    flip=one(set(first))
    if one(set(get('ones',[U]*8))):
        reply=get('static',LABELS+[0]*4)
        e=one(i for i in FLAGS if [(row>>i)&1 for row in LABELS]==reply[:4])
        law='Rewire' if e else ['Keep','Invert'][flip]
        ids=[i for i in FLAGS if i!=e][:8]+[e]
        spec=(e,)
    else:
        f,w=anchor(get)
        law=['Sequence','Concurrent'][f]
        fields=starts(get,f,w)
        a,b,c,d,e=fields
        last=cancel(get,f,fields)
        early=cancel(get,f,fields,last)
        ids=[a,b,*early,c,d,*last,e]
        spec=(f,*ids)
    proof=dict(assignment=ids,law=law,solved=used,flip=flip)
    rng=Random(77221)
    while used<32:
        get('fill',[rng.randrange(4096) for _ in range(8)])
    return spec,proof


def equivalent(s,t):
    return s==t or len(t)==10 and t[0]==1 and s==(1,*t[5:9],*t[1:5],t[9])
