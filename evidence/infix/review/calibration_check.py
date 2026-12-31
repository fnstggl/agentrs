"""Constructive certificates and synthetic checks for black-box infix calibration."""
from itertools import product
from math import factorial
from random import Random
import json
if __package__:
    from . import calibrate as c
else:
    import calibrate as c


def check(ok,msg):
    if not ok:raise ValueError(msg)


def binary(op,a,b):
    return (min(a,b),max(a,b),min(6,a+b),max(0,a-b),abs(a-b),(a+b)//2,6-abs(a-b))[op]


def evaluate(style,table,expression):
    check(1<=len(expression)<=6 and 0<=expression[0]<7,'legal expression')
    y=expression[0]
    stack=[]
    for k in expression[1:]:
        check(type(k) is int and 7<=k<154,'packed key')
        ident,value=divmod(k,7)
        level,op=divmod(table[ident-1],7)
        if style=='immediate':
            y=binary(op,y,value)
            continue
        while stack and stack[-1][0]>=level:
            if level==stack[-1][0]==0 and style=='pending':break
            _,f,left=stack.pop()
            y=binary(f,left,y)
        stack.append((level,op,y))
        y=value
    while stack:
        _,op,left=stack.pop()
        y=binary(op,left,y)
    return y


def group(f):
    return [f,f+7,f+14]


def install(f,rank):
    keys=list(range(21))
    for i,v in zip(group(f),rank,strict=True):
        keys[i]=f+7*v
    return keys


def local():
    for f in range(7):
        check(binary(f,1,5)==c.OPCODES[f],'primitive meaning')
    check(len(set(c.OPCODES))==7,'primitive replies')
    anchor=[]

    for i in range(13):
        if i==12:
            style,rank='immediate',(0,1,2)
        else:
            style=c.LAWS[i//6]
            rank=c.RANKS[i%6]
        keys=install(3,rank)
        def call(x):
            return evaluate(style,keys,c.word(x,group(3)))
        first=call(c.ROOT)
        check(int(c.FIRST[i])==first,'subtraction root')
        for pattern,replies in c.NEXT.values():
            check(int(replies[i])==call(pattern),'subtraction reply')
        second=call(c.NEXT[first][0])
        check(c.start(first,second)==(style,rank),'unknown anchor')
        anchor.append([first,second])
    check(len({tuple(x) for x in anchor})==13,'anchor collision')
    tables={}
    for mode,law in enumerate(c.LAWS):
        known={3}
        results=[]
        for a,f,*table in c.STEPS:
            check(a in known and f not in known,'unavailable key')
            pattern,expected=table[2*mode:2*mode+2]
            packed=c.word(pattern,group(f)+group(a))
            replies=[evaluate(law,install(f,rank),packed) for rank in c.RANKS]
            check(len(set(replies))==6 and replies==list(map(int,expected)),'not injective')
            results.append(dict(anchor=a,target=f,replies=replies))
            known.add(f)
        check(known==set(range(7)),'unresolved groups')
        tables[law]=results
    return dict(anchor=anchor,steps=tables,covered=2*6**7+1)


def proof():
    counts=[]
    for f in range(7):
        row=[]
        for g in range(7):
            witnesses=0
            for a,b,d in product(range(7),repeat=3):
                lhs=binary(g,binary(f,a,b),d)
                rhs=binary(f,a,binary(g,b,d))
                witnesses+=int(lhs!=rhs)
            check(f==g or witnesses>0,'cross-associative pair')
            row.append(witnesses)
        counts.append(row)
    neutral=[f for f in range(7) if all(binary(f,a,0)==a for a in range(7))]
    check(2*(3*len(neutral))>21,'joint neutral')
    n=factorial(21)
    known=1+2*6**7
    unknown=2*n+n//6**7
    check(7**23<2*n<=unknown<7**24 and 7**6<known<7**7,'count bounds')
    return dict(ordered_witnesses=counts,neutral_at_zero=neutral,structural=2*n,
                fixed_coding=unknown,after_names=known,identification_lower_bound=25,
                additional_lower_bound=7)


def examples():
    # Low subtraction, high capped sum in the identity dictionary.
    keys=list(range(21))
    out=[]
    for pair,append in [([[2,33],[0,119]],122),([[6,33],[1,119]],32)]:
        final=[p+[append] for p in pair]
        before={}
        after={}
        for style in ('immediate',*c.LAWS):
            before[style]=[evaluate(style,keys,t) for t in pair]
            after[style]=[evaluate(style,keys,t) for t in final]
            check(len(set(before[style]))==1,'prefix collision')
        check(len(set(after['immediate']))==1 and len(set(after['pending']))>1,'latent dependence')
        out.append(dict(prefix=pair,append=append,initial=before,after=after))
    return out


def trial(style,keys,rev,all_keys):
    paid=[]
    def ask(x):
        z=evaluate(style,keys,x)
        y=6-z if rev else z
        paid.append((x,y))
        return y
    (mode,mapping),flag,tape=c.identify(ask,all_keys)
    check(flag==rev and mode==style,'mode or coding')
    check(sorted(mapping)==list(range(21)),'not a dictionary')
    if style=='immediate':
        check([a%7 for a in mapping]==[a%7 for a in keys],'wrong immediate semantics')
    else:
        check(mapping==keys,'incorrect structural dictionary')
    check(paid==list(zip(tape['x'],tape['y'],strict=True)),'purchase receipt')
    check(tape['x'][:2]==[[1],[1,12]],'commissioning')
    check(len(paid)==(24 if style=='immediate' else 30)-int(not all_keys),'budget')
    ratings=sum(len(x) for x,_ in paid)
    return dict(resets=len(paid),ratings=ratings,packed=ratings,buttons=ratings-len(paid),
                settings=2*ratings-len(paid),replies=len(paid))


def run():
    rng=Random(4193839)
    costs={}
    count=0
    for _ in range(64):
        keys=rng.sample(range(21),21)
        for style,rev,every in product(('immediate',*c.LAWS),(False,True),(False,True)):
            charges=trial(style,keys,rev,every)
            label=style+('-all' if every else '-infer-last')
            check(costs.setdefault(label,charges)==charges,'variable cost')
            count+=1
    return dict(certificate=local(),lower=proof(),witnesses=examples(),trials=count,costs=costs)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
