"""After scoring only. Find a proof of impossibility or exact expressivity for
each frozen graph, including strings beyond all measured horizons.
"""
from pathlib import Path
from random import Random
from collections import Counter
import sys,json
from .signal_editor import options,signals,body,Bill,check
from .signal_world import words,host

def reference(h,i,k):
    # Mirror the private-to-the-learner transition semantics for audit only.
    r=Random(h*73931+i)
    rules=[]
    while len(rules)<3:
        rule=[r.randrange(4) for _ in range(4)]
        if 1 in rule and 2 in rule: rules.append(rule)
    tr=[]
    labels=[]
    for s in range(8):
        x,y,z=bits=[(s>>j)&1 for j in range(3)]
        labels.append(dict(inhibit=x*(1-y),unequal=(x+y)%2,switch=(y,x)[z],keep=x,invert=1-x)[k])
        row=[]
        for u in range(4):
            row.append(sum((1<<j)*((b,1,0,1-b)[rules[j][u]]) for j,b in enumerate(bits)))
        tr.append(row)
    return tr,labels

def prove(g,ref,head=None):
    # Two histories give an impossibility certificate if they reach the same
    # deployed state with different terminal answers. Otherwise BFS exhaustion
    # proves a state-only output function exists on every finite word.
    T,out=ref
    todo=[(0,0)]
    path={(0,0):()}
    classes={}
    correct=True
    for p,q in todo:
        word=path[p,q]
        if head is not None and head[p]!=out[q]: correct=False
        if p in classes and classes[p][0]!=out[q]:
            return False,False,[classes[p][1],word]
        classes[p]=out[q],word
        for a in range(4):
            dest=g[p][a],T[q][a]
            if dest not in path:
                path[dest]=word+(a,)
                todo.append(dest)
    return True,correct,None

def read(folder):
    totals={}
    cases=[]
    for h in range(89801,89817):
        r=json.loads((Path(folder)/f'{h}.json').read_text())
        for j in r['jobs']:
            i,k=j['i'],j['k']
            stats=totals.setdefault(k,Counter())
            stats['jobs']+=1
            a,b,d,test=words(h,i)
            ref=reference(h,i,k)
            ask=host(h,i,k)
            for w in a+b+d+test:
                s=0
                for u in w: s=ref[0][s][u]
                check(ref[1][s]==ask(w))
            cs,_,_=options(signals(a+b+d),j['idx'],j['y'])
            pool=[body(c,Bill()) for c in cs]
            edit=j['edit']
            g=[row[:] for row in pool[edit['origin']]]
            for s,u,old,new in edit['edits']:
                check(g[s][u]==old)
                if new==len(g): g.append(g[old][:])
                g[s][u]=new
            check(g==j['log']['16']['live']['g'])
            stats['edits']+=bool(edit['edits'])
            stats['tries']+=edit['tries']
            stats['splits']+=len(g)>len(pool[edit['origin']])
            available=any(prove(z,ref)[0] for z in pool)
            stats['any_original']+=available
            if edit['edits']:
                stats['real_delta']+=j['log']['32']['live']['correct']-j['log']['32']['uncut_pool']['correct']
                stats['rollback_delta']+=j['log']['32']['live']['correct']-j['log']['32']['cut']['correct']
            for name in ('uncut_pool','live','learned','cold','forecast'):
                z=j['log']['32'][name]
                possible,exact,witness=prove(z['g'],ref,z['head'])
                stats[name+'_possible']+=possible
                stats[name+'_exact']+=exact
                if name=='live':
                    stats['potential_missed']+=available and not possible
                    stats['rescued']+=possible and not available
                    if witness:
                        check(ask(witness[0])!=ask(witness[1]))
                        cases.append([h,i,k,witness])
    return dict(counts=totals,witnesses=cases)

if __name__=='__main__':
    print(json.dumps(read(sys.argv[1]),separators=(',',':')))
