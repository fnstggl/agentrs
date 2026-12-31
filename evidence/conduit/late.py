"""Late diagnostic. Reuse one checkpoint, vary only the last block or reopening rule."""
import sys
import numpy as np
from . import bank,grade,host,port
from .records import archive,read,measure,total,canonical,digest,require,eligible
from .revise import priors

START=692400


def sparse(r,n):
    p=r.random((n,8,30)).argsort(axis=-1)[:,:,:2]
    return (1<<p).sum(-1).tolist()


def orders(g,k):
    r=np.random.default_rng(g+814000)
    common=port.OPEN+sparse(r,22)
    extra=r.integers(1<<30,size=(8,8)).tolist()
    extra[0][0]=port.FULL
    neutral=sparse(r,8)
    spec,h=host.device(g,k)
    for word in common+extra+neutral:
        port.validate(word)
    y=host.response(spec,h,common).tolist()
    def branch(x):
        return dict(x=x,y=host.response(spec,h,x).tolist(),moves=len(x)*26)
    arms={m:branch(x) for m,x in [('actual',extra),('replay',common[2:10]),('neutral',neutral)]}
    return dict(x=common,y=y,branches=arms,moves=624+sum(b['moves'] for b in arms.values()))


def insert(group,spec,x,y):
    m,p=spec
    if group['mode']!=m or not m:
        return 'conflict' if m!=group['mode'] else 'single'
    if p in group['offers']:
        return 'duplicate'
    a=np.array(x)
    prev=np.zeros_like(a)
    prev[:,1:]=a[:,:-1]
    b=np.ones((3,*a.shape),int)
    for level in range(5):
        inp=prev if m==2 and level<2 else a
        on=np.array([(inp>>j)&1 for j in p[6*level:6*level+6]])
        b=(on[::2]&b)|np.roll(on[1::2]&b,1,axis=0)
    miss=int(((b.max(0)^y[0][0])!=np.array(y)).sum())
    group['offers'].append(p)
    group['errors'].append(miss)
    return 'kept'


def run(x,y,par,selector,previous=None):
    group=bank.generate(x,y,'long' if selector=='center' else 'block')
    old=insert(group,previous,x,y) if previous is not None else 'fresh'
    z=bank.release(x,y,group,par,selector)
    return dict(z,group=group,old=old)


def unit(g,k,params):
    t,fee=measure(orders,g,k)
    par,load=params
    x,y=t['x'],t['y']
    def fit(n,previous=None,branch='actual',selector='guided'):
        d=t['branches'][branch]
        a,b=(x+d['x'])[:n],(y+d['y'])[:n]
        z,c=measure(run,a,b,par,selector,previous)
        return dict(z,cost=total(c,load) if selector=='guided' else c,build=c)
    first=fit(16)
    mid=fit(24,first['spec'])
    later=mid['spec']
    arms=dict(frozen=first,held=mid,open=fit(32,later),fresh=fit(32),
              long=fit(32,selector='center'),replay=fit(32,later,'replay'),
              neutral=fit(32,later,'neutral'))
    return dict(t,g=g,k=k,sha=digest(canonical(t)),cost=fee,ok=eligible(fee),arms=arms,load=load)


def evaluate(t):
    g,k=t['g'],t['k']
    a=t['branches']['actual']
    tape=dict(x=t['x']+a['x'],y=t['y']+a['y'],ok=t['ok'])
    goal=host.goals(g)
    actual=host.response(*host.device(g,k),goal)
    result={}
    for m,z in t['arms'].items():
        out={}
        for n in ((16,32) if m=='frozen' else (32,)):
            v=grade.grade_one(tape,z,n,goal,actual)
            if m in ('open','replay','neutral','held'):
                costs=[t['arms'][s]['build'] for s in (['frozen'] if m=='held' else ['frozen','held'])]
                ok=eligible(total(*costs,z['cost'],v['fee'])) and t['ok']
                v['ok']=ok
                if not ok:
                    v['q']=0.
            out[n]=v
        result[m]=out
    return dict(g=g,k=k,sha=t['sha'],arms=result)


if __name__=='__main__':
    if sys.argv[1]=='fit':
        params={g:priors(g-200)['guided'] for g in range(START,START+8)}
        archive('late',lambda g,k:unit(g,k,params[g]),start=START)
    elif sys.argv[1]=='grade':
        t=read('late',START)
        archive('grade-late',lambda g,k:evaluate(t[g,k]),start=START)
    else:
        raise ValueError('action')
