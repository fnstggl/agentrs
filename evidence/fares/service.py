"""Arrivals with progressively longer evidence. No evaluator state in service."""
import json
import numpy as np
from . import port,grade,host,guided,search
from .compile import emit
from .records import archive,read,FIRST,canonical,digest,total,eligible,measure,require

STEPS=(4,8,16,32)
MODES=('carry','fresh','cache','increment','small','consensus','whole','final')


def parse(b):
    return np.frombuffer(bytes.fromhex(b),'u1').reshape(-1,26)


def advance(mode,h,x,y,old):
    port.check(x,y)
    require(mode in MODES,'arm')
    keep=mode in ('carry','cache','increment')
    w=dict(input=digest(canonical([x,y])),previous=digest(old),action='start')
    proposal=None
    bank=None
    if old:
        stored=json.loads(old)
        require(keep,'unexpected state')
        n=stored['n']
        a=parse(stored['bank'])
        e=np.array(stored['e'])+(search.simulate(a,x[n:])!=np.abs(y[n:])).sum(1)
        w.update(old=len(e),old_ticks=int(len(e)*np.size(x[n:])),loss=e.tolist(),action='rebuild')
        if min(e)*100<=12*len(y):
            w['action']='reuse'
            if mode=='carry':
                proposal,w['vote']=guided.score(a,e,dict(ticks=0))
            else:
                proposal=search.unpack(a[0])
            bank,loss=a,e
    if proposal is None:
        if mode in ('small','consensus','whole'):
            args={'small':(12,400,0),'consensus':(48,1536,0),'whole':(80,3072,1)}
            proposal,w['search']=search.solve(x,y,*args[mode])
            # Original nominal tick counter includes an extra endpoint pass.
            u=w['search']
            w['excess']=0 if u['stop']else int(2*u['chains']*np.size(x))
        else:
            bank,loss,_,log=guided.hypotheses(h,x,y,guided.SETTINGS['guide'])
            vote,t=bank,loss
            if old and mode=='carry':
                vote,t=np.vstack([a,bank]),np.r_[e,loss]
            proposal,w['search']=guided.score(vote,t,log)
    after=b''
    if keep:
        start=len(y)
        if mode!='carry':
            bank=search.pack(proposal)[None]
            if mode=='cache':
                start=0
                loss=np.zeros(1,int)
            elif w['action']!='reuse':
                loss=(search.simulate(bank,x)!=np.abs(y)).sum(1)
                w['recount']=int(np.size(x))
        require(len(bank)<=120,'size')
        after=canonical(dict(bank=bank.tobytes().hex(),n=start,e=loss.tolist()))
    w.update(new=digest(after),bytes=len(after))
    return emit(proposal),w,after


def unit(t):
    g,k=t['g'],t['k']
    paths=host.goals(g,k)
    arms={}
    for mode in MODES:
        rows={}
        state=b''
        charges=[]
        for n in ((32,) if mode=='final'else STEPS):
            (body,w,state),fee=measure(advance,mode,g-FIRST,t['x'][:n],t['y'][:n],state)
            row=grade.one(t,dict(body,cost=fee),n,paths)
            charges.extend([fee,row['fee']])
            cumulative=total(*charges)
            if not eligible(cumulative,20):
                row.update(ok=False,q=0.)
            rows[n]=dict(body=body,work=w,charge=fee,score=row,cumulative=cumulative)
        arms[mode]=rows
    require(arms['fresh'][32]['body']==arms['final'][32]['body'],'final-only reset')
    return dict(g=g,k=k,sha=t['sha'],buy=t['cost'],arms=arms)


if __name__=='__main__':
    t=read('buy-rival')
    archive('service',lambda g,k:unit(t[g,k]))
