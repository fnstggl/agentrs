"""Learn a sparse recurrent Boolean graph from a resettable binary sensor.
Each register is the predicted answer to a discovered future test.
Infer dependencies from conflicting examples, never enumerate gate functions.
"""
from itertools import combinations
import json
from .graph import check,index,Program


def support(xs,ys,limit):
    # Smallest set of columns hitting every opposite-answer pair.
    # Require witnesses for every entry of the resulting local truth table.
    for n in range(min(limit,len(xs))+1):
        for use in combinations(range(len(xs)),n):
            outputs=[None]*(1<<n)
            for t,y in enumerate(ys):
                i=sum(xs[j][t]<<b for b,j in enumerate(use))
                if outputs[i] is not None and outputs[i]!=y:
                    break
                outputs[i]=y
            else:
                if None not in outputs:
                    return list(use),outputs
    return None


def discover(prefixes,ask,actions,cap=12,limit=12000,degree=4):
    """Actions are opaque nonnegative integers. Only one terminal bit per query."""
    check(() in prefixes and 1<=actions<=32 and 1<=cap<=32 and 0<=degree<=8)
    cache={}
    def query(w):
        if w not in cache:
            check(len(cache)<limit)
            cache[w]=index(ask(w),2)
        return cache[w]
    def column(test):
        return tuple(query(p+test) for p in prefixes)
    tests=[()]
    xs=[column(())]
    log=[]
    def bill(reason):
        return dict(calls=len(cache),moves=sum(map(len,cache)),tests=tests,events=log,reason=reason)
    if min(xs[0])==max(xs[0]):
        return None,bill('constant sample')
    while True:
        unresolved={}
        rules=[]
        for test in tests:
            row=[]
            for a in range(actions):
                suffix=(a,)+test
                ys=column(suffix)
                rule=support(xs,ys,degree)
                if rule is None:
                    unresolved[suffix]=ys
                row.append(rule)
            rules.append(row)
        if not unresolved:
            graph=dict(init=[query(t) for t in tests],update=rules)
            return json.dumps(graph,sort_keys=True,separators=(',',':')),bill('closed on observations')
        if len(tests)==cap:
            return None,bill('state cap')
        # Maximize newly distinguished pairs. Favor simple future tests on ties.
        def merit(test):
            counts={}
            for x,y in zip(zip(*xs),unresolved[test]):
                counts.setdefault(x,[0,0])[y]+=1
            return sum(a*b for a,b in counts.values()),-len(test)
        best=max(unresolved,key=merit)
        log.append(dict(new=best,split=merit(best)[0],open=len(unresolved)))
        xs.append(unresolved[best])
        tests.append(best)


def emit(raw,head=0,neg=0):
    g=json.loads(raw)
    n=len(g['init'])
    check(len(g['update'])==n and 0<n<=32)
    memo={}
    nodes=[]
    def make(*ins):
        if ins not in memo:
            memo[ins]=len(nodes)
            nodes.append(list(ins))
        return memo[ins]
    token=make('input')
    cells=[make('read',i) for i in range(n)]
    off,on=make('constant',0),make('constant',1)
    def lower(use,table):
        if not use:
            return (off,on)[index(table[0],2)]
        lo=lower(use[1:],table[::2])
        hi=lower(use[1:],table[1::2])
        bit=cells[index(use[0],n)]
        if lo==hi:
            return lo
        if (lo,hi)==(off,on):
            return bit
        return make('select',make('compare',bit,off),lo,hi)
    width=len(g['update'][0])
    for j,choices in enumerate(g['update']):
        check(len(choices)==width and width>0)
        cases=[]
        for use,table in choices:
            check(len(use)<=8 and len(table)==1<<len(use))
            cases.append(lower(use,table))
        z=cases[-1]
        for a in reversed(range(width-1)):
            if cases[a]!=z:
                z=make('select',make('compare',token,make('constant',a)),cases[a],z)
        make('write',j,z)
    out=cells[index(head,n)]
    if index(neg,2):
        out=make('affine',out,-1,1)
    return Program(dict(initial=g['init'],nodes=nodes,out=out))


def refit(raw,examples):
    p=emit(raw)
    counts=[0]*len(p.initial)
    for w,y in examples:
        s=p.initial
        for a in w:
            s=p.step(s,a)[0]
        counts=[c+(x!=index(y,2)) for x,c in zip(s,counts)]
    errors=[(min(c,len(examples)-c),j,int(c>len(examples)/2)) for j,c in enumerate(counts)]
    _,j,neg=min(errors)
    return emit(raw,j,neg).dump()


def rebase(raw):
    """Change coordinates while keeping the first sensor bit and all futures.
    Small exact implementation. One candidate is a previous next-bit expression.
    """
    from itertools import product
    current=json.loads(raw)
    n=len(current['init'])
    check(1<=n<=10)
    states=list(product((0,1),repeat=n))
    def cost(g):
        return sum(len(table) for row in g['update'] for use,table in row)
    log=[]
    while True:
        p=emit(json.dumps(current))
        rows={s:[p.step(s,a)[0] for a in range(len(current['update'][0]))] for s in states}
        best=current
        witness=None
        tried=0
        rejected=0
        columns={tuple(rows[s][a][j] for s in states) for a in range(len(rows[states[0]])) for j in range(n)}
        for i in range(1,n):
            for col in sorted(columns):
                tried+=1
                subst={s:s[:i]+(bit,)+s[i+1:] for s,bit in zip(states,col)}
                if len(set(subst.values()))!=len(states):
                    rejected+=1
                    continue
                after={subst[s]:[subst[x] for x in rows[s]] for s in states}
                moves=[]
                for j in range(n):
                    cases=[]
                    for a in range(len(rows[states[0]])):
                        bits=[after[x][a][j] for x in states]
                        use=[k for k in range(n) if any(b!=bits[l^(1<<(n-1-k))] for l,b in enumerate(bits))]
                        table=[None]*(1<<len(use))
                        for x,y in zip(states,bits):
                            table[sum(x[k]<<b for b,k in enumerate(use))]=y
                        cases.append((use,table))
                    moves.append(cases)
                variant=dict(init=subst[tuple(current['init'])],update=moves)
                if cost(variant)<cost(best):
                    best=variant
                    witness=dict(cell=i,values=col)
        log.append(dict(before=cost(current),after=cost(best),tried=tried,noninvertible=rejected,change=witness))
        if not witness:
            return json.dumps(current,sort_keys=True,separators=(',',':')),log
        current=best
