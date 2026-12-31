"""A post-search decision on two already generated programs, without examiner scores."""
import sys
from .secondary import RECEIVER,assess
from .records import FIRST,read,archive,measure,digest,canonical,total,require
from .returns import load
from .solve import release
from .veto import select


def local(t,q):
    g,k=t['g'],t['k']
    require(q['sha']==t['sha'],'joint transcript')
    w,c=measure(load,g)
    arms,logs={},{}
    for n,tail in [(16,''),(32,'-cold')]:
        x,y=t['x'][:n],t['y'][:n]
        base,edit=(q['arms'][m+tail] for m in ('seed','joint'))
        (choices,l),fee=measure(select,x,y,base['sp'],edit['sp'],w)
        # Pessimistically charge both full releases including their shared initialization.
        bill=total(base['cost'],edit['cost'],fee,c)
        for m,sp in choices.items():
            arms[m+tail]=release(sp,bill)
        logs[n]=dict(prefix=digest(canonical([x,y])),details=l,all=total(
            bill,*(arms[m+tail]['compile'] for m in choices)),choice=fee,load=c)
    return dict(g=g,k=k,sha=t['sha'],arms=arms,logs=logs)


def transfer(t,q):
    g,k=t['g'],t['k']
    require(q['sha']==t['sha'],'receipt transcript')
    w,c=measure(load,FIRST+g-RECEIVER)
    x,y=t['x'],t['y']
    base=q['arms']['delete']
    arms,logs={},{}
    for name in ('transfer','wrong','mislead','oracle','restore','reverse'):
        edit=q['arms'][name]
        (choices,l),fee=measure(select,x,y,base['sp'],edit['sp'],w)
        for m,sp in choices.items():
            arms[name+'-'+m]=release(sp,total(base['cost'],edit['cost'],fee,c))
        logs[name]=dict(prefix=digest(canonical([x,y])),details=l,choice=fee,load=c)
    for m in ('true','shift','sse'):
        require(arms['restore-'+m]['raw']==arms['transfer-'+m]['raw'],'restored bytes')
    return dict(g=g,k=k,sha=t['sha'],arms=arms,logs=logs,donor=q['donor'],discovery=q['discovery'])


if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='recipient':
            t,q=read('buy-recipient',RECEIVER),read('bind',RECEIVER)
            archive('accept',lambda g,k:transfer(t[g,k],q[g,k]),start=RECEIVER)
        elif b=='judge':
            t,q=read('buy-recipient',RECEIVER),read('accept',RECEIVER)
            def mark(g,k):
                z,c=measure(assess,t[g,k],q[g,k],'recipient')
                return dict(z,cost=c)
            archive('grade-accept',mark,start=RECEIVER)
        else:
            t,q=read('buy-'+b),read('joint-'+b)
            archive('veto-'+b,lambda g,k:local(t[g,k],q[g,k]))
