"""Readout and root-cause checks after the selected artifact is locked."""
from collections import deque
import sys
import numpy as np
from .records import read,archive,require,digest,canonical,measure
from .logic import restore,release
from .grade import evaluate,reference
from .host import install,marks
from .edits import ROLE,UNARY
from .bind import syntax
from .search import stable

INDEX={tuple(t):i for i,t in enumerate(ROLE)}


def step(vm,state):
    x=np.arange(4096)
    values=[]
    later=list(state)
    for op,*a in vm.ops:
        if op=='input':
            u=x
        elif op=='constant':
            u=a[0]
        elif op=='read':
            u=state[a[0]]
        elif op=='write':
            later[a[0]]=values[a[1]]
            u=None
        elif op=='compare':
            u=values[a[0]]==values[a[1]]
        elif op=='select':
            u=np.where(values[a[0]],values[a[1]],values[a[2]])
        elif op=='gather':
            u=np.asarray(a[1])[values[a[0]]]
        else:
            raise ValueError('instruction')
        values.append(u)
    next_state=np.zeros_like(x)
    for j,v in enumerate(later):
        next_state+=np.asarray(v)<<j
    return values[vm.out],next_state


def output(vm,w):
    state=vm.initial
    values=[]
    for t in w:
        state,v=vm.step(state,t)
        values.append(v)
    return values


def witness(q,s,ref,g,k,cache):
    a,b=restore(q),restore(ref)
    ids,flip=install(g,k)
    seen={(a.initial,b.initial)}
    todo=deque([(a.initial,b.initial,[])])
    def advance(vm,h,state):
        if (h,state) not in cache:
            cache[h,state]=step(vm,state)
        return cache[h,state]
    def unpack(j,n):
        return tuple((j>>t)&1 for t in range(n))
    tested=0
    while todo:
        u,v,p=todo.popleft()
        left,next_l=advance(a,q['sha'],u)
        right,next_r=advance(b,ref['sha'],v)
        tested+=4096
        bad=np.flatnonzero((left^s)!=(right^flip))
        if len(bad):
            word=p+[int(bad[0])]
            x=[r^s for r in output(a,word)]
            y=marks(k,ids,flip,word)
            require(x[:-1]==y[:-1] and x[-1]!=y[-1] and
                    y==[z^flip for z in output(b,word)],'counterexample')
            return dict(exact=False,word=word,actual=x,expected=y,tests=tested)
        _,states=np.unique(next_l+16*next_r,return_index=True)
        for i in sorted(map(int,states)):
            pair=unpack(int(next_l[i]),len(u)),unpack(int(next_r[i]),len(v))
            if pair not in seen:
                seen.add(pair)
                todo.append((*pair,p+[i]))
    return dict(exact=True,tests=tested,pairs=len(seen))


def reach(g,k):
    a,_=install(g,k)
    if k in ('Keep','Invert','Rewire'):
        return [[a[8] if k=='Rewire' else 0,-1,-1,-1]]
    r,s=INDEX[tuple(a[:4])],INDEX[tuple(a[4:8])]
    if k=='Sequence':
        return [[a[8],s,1,UNARY+r]]
    return [[a[8],s,0,UNARY+r],[a[8],r,0,UNARY+s]]


def grade(t,f,ref,goal):
    require(f['sha']==t['sha']==ref['sha'] and stable(f)==ref['seal'] and ref['actions']==0,'path')
    for n in (16,32):
        require(f['logs'][str(n)]['prefix']==digest(canonical([t['x'][:n],t['y'][:n]])),'prefix')
    scores=evaluate(t,f['arms'],goal)
    g,k=t['g'],t['k']
    oracle=release(reference(g,k))
    cache={}
    tests={}
    spellings=reach(g,k)
    for suffix in ('','-cold'):
        q=f['arms']['live'+suffix]
        for p,u in scores['live'+suffix].items():
            for m in ('sham','restore'):
                other=scores[m+suffix][p]
                require(m=='sham' or other['artifact']==u['artifact'],'restore')
                require(u['prediction']==other['prediction'],'sham')
        for m in ('live','cut','restore'):
            arm=f['arms'][m+suffix]
            tests[m+suffix]=witness(arm,arm['head']['flip'],oracle,g,k,cache)
        require(tests['restore'+suffix]==tests['live'+suffix],'reinsert')
        for m,log in f['logs']['32' if suffix else '16']['notes'].items():
            arm=f['arms'][m+suffix]
            require(syntax(arm['code'])==arm['tree'],'deployment')
            valid=[o['rank'] for o in log['offers'] if
                   any(code[:3]==o['code'][:3] for code in spellings)]
            for row in scores[m+suffix].values():
                row['reference_selected']=arm['code'] in spellings
                row['reference_available']=bool(valid or spellings[0][1]==-1)
                row['first_matching_site']=min(valid,default=None)
                row['exact_sites']=sum(o['exact']>0 for o in log['offers'])
    return dict(arms=scores,tests=tests,spellings=spellings)


def unit(t,*args):
    v,c=measure(grade,t,*args)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cost=c,**v)


if __name__=='__main__':
    goals=read('goals')
    for b in sys.argv[1:]:
        t=read('tapes-'+b)
        v=read('search-'+b)
        audit=read('search-again-'+b)
        archive('judged-'+b,lambda g,k:unit(t[g,k],v[g,k],audit[g,k],goals[g,k]))
