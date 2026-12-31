"""Revision one. Optimize both axes at initialization only."""
import sys
import numpy as np
from . import editor,inverse
from .receiver import decode
from .secondary import RECEIVER
from .train import frozen
from .records import FIRST,measure,read,archive,total,require,canonical,digest
from .solve import release,unit


def initial(x,y,payload):
    layout=decode(payload)
    layouts=[layout] if layout else inverse.ALL
    z=inverse.fit(x,y,layouts,starts=3,steps=16)
    i=int(z['loss'].argmin())
    sp=inverse.specs(z)[i]
    return sp,dict(index=i,path=z['path'],loss=z['loss'].tolist(),sp=sp)


def pair(x,y,w):
    (sp,info),cost=measure(initial,x,y,b'')
    q,g=measure(editor.guard,x,y,sp)
    arms={'seed':release(q[0],total(cost,g))}
    logs=dict(ini=info,guard=q[1])
    for m,choice in (('joint','learn'),('joint-loss','loss')):
        (out,l),bill=measure(editor.solve,x,y,w,choice,None,sp)
        arms[m]=release(out,total(cost,bill))
        logs[m]=l
    return arms,logs


def full(t):
    weights,c=measure(frozen,t['g'],1000)
    z=unit(t,lambda x,y:pair(x,y,weights['true']))
    for a in z['arms'].values():
        a['cost']=total(a['cost'],c)
    return dict(z,setup=c)


def bind(x,y,param,payload):
    sp,trace=initial(x,y,payload)
    layout=decode(payload)
    out,l=editor.solve(x,y,param,layout=layout,start=sp)
    return out,dict(ini=trace,solve=l)


def receive(t,old):
    g,k=t['g'],t['k']
    x,y=t['x'],t['y']
    weights,load=measure(frozen,FIRST+g-RECEIVER,1000)
    arms,logs={},{}
    require(t['sha']==old['sha']==digest(canonical([x,y])),'shared receiver')
    prior={m:bytes(obj['message']) for m,obj in old['logs'].items()}
    prior['reverse']=prior['transfer'][::-1]
    for m,payload in prior.items():
        (out,l),cost=measure(bind,x,y,weights['true'],payload)
        arms[m]=release(out,total(load,old['encoding'],cost))
        logs[m]=dict(message=list(payload),trace=l,fit=cost)
    require(arms['transfer']['raw']==arms['restore']['raw'] and
            logs['transfer']['trace']==logs['restore']['trace'],'restoration')
    return dict(g=g,k=k,sha=t['sha'],arms=arms,logs=logs,load=load,encoding=old['encoding'],
                donor=old['donor'],opposite=old['opposite'],discovery=old['discovery'])


if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='recipient':
            t=read('buy-recipient',RECEIVER)
            q=read('recipient',RECEIVER)
            archive('bind',lambda g,k:receive(t[g,k],q[g,k]),start=RECEIVER)
        elif name=='judge':
            from .secondary import assess
            t=read('buy-recipient',RECEIVER)
            q=read('bind',RECEIVER)
            def grade(g,k):
                z,c=measure(assess,t[g,k],q[g,k],'recipient')
                return dict(z,cost=c)
            archive('grade-bind',grade,start=RECEIVER)
        else:
            t=read('buy-'+name)
            archive('joint-'+name,lambda g,k:full(t[g,k]))
