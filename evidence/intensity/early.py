"""Early incidence of the target at the original frozen and fresh checkpoints."""
import sys
import numpy as np
from .records import read,archive,total,measure,canonical,digest,require
from .live import install,CHECKS,SCALE
from .editor import solve
from .compile import emit
from .grade import grade_one
from .port import BASE,price


def early(t):
    g,k=t['g'],t['k']
    prior,load=measure(install,g,{**CHECKS,**SCALE})
    windows={}
    for n in (1,2,4,8):
        x,y=t['x'][:n],t['y'][:n]
        arms={}
        for m,w in prior.items():
            if n<=2 and m!='live':
                continue
            (sp,l),c=measure(solve,x,y,w)
            if n<=2:
                require(sp==BASE,'anchor guard')
            z,b=measure(emit,sp)
            arms[m]=dict(z,cost=total(c,b,load),fit=c,compile=b,trace=digest(canonical(l)),
                         trials=sum(r['raw'] for r in l['path']))
        windows[n]=dict(arms=arms,bill=price(n),prefix=digest(canonical([x,y])))
    return dict(g=g,k=k,sha=t['sha'],load=load,windows=windows)


def assess(t,z,ref):
    from .host import goals,response,device
    g,k=t['g'],t['k']
    goal=goals(g)
    actual=response(*device(g,k),goal)
    head=np.linalg.lstsq(np.empty((0,3)),np.empty(0),rcond=None)[0]
    require(not head.any(),'empty')
    zero=int((abs(actual)<=160).sum())
    windows={}
    for n,r in z['windows'].items():
        require(r['prefix']==digest(canonical([t['x'][:int(n)],t['y'][:int(n)]])),'early scope')
        arms={m:grade_one(t,a,int(n),goal,actual) for m,a in r['arms'].items()}
        if int(n) in (4,8):
            j=0 if n=='4' else 1
            u=ref['multi']['cold'][j]
            require(u['sha']==arms['live']['artifact'] and u['hits']==arms['live']['hits'],'cold')
        windows[n]=arms
    return dict(g=g,k=k,sha=t['sha'],zero=zero,windows=windows)


if __name__=='__main__':
    for b in sys.argv[2:]:
        t=read('buy-'+b)
        if sys.argv[1]=='solve':
            archive('early-'+b,lambda g,k:early(t[g,k]))
        else:
            z=read('early-'+b)
            ref=read('grade-work-'+b)
            def grade(g,k):
                q,c=measure(assess,t[g,k],z[g,k],ref[g,k])
                return dict(q,cost=c)
            archive('grade-early-'+b,grade)
