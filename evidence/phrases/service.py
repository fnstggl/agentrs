"""Time conventional reuse with public replies and independent requests."""
import json
from math import fsum
import numpy as np
from lab.phrase_cost import execute,head
from .constraints import aligned,compact,closure,clauses,LAWS
from .solve import emit
from .records import archive,read,require,digest,canonical,measure,eligible

METHODS=('fresh','cache','incremental','replay')
CAPS=(4,8,16,32)


def encode(h):
    return {k:dict(fixed=r['fixed'].tolist(),index=r['index'].tolist(),masks=r['masks'].tolist())
            for k,r in h.items()}


def extend(a,d,state):
    modes={}
    for law in (state['modes'] if state else LAWS):
        offset=state['n'] if state else 0
        table,possible=clauses(a[offset:],d[offset:],law)
        if state:
            old=state['modes'][law]
            f=np.asarray(old['fixed']).ravel()
            idx=np.where(f>=0)[0]
            add=np.column_stack([idx,np.full((len(idx),2),576)])
            known=f[idx,None]==np.arange(8)
            masks=np.asarray(old['masks'],dtype=np.int32)
            bits=(masks[:,None]>>np.arange(8))&1
            table=np.vstack([table,add,np.array(old['index'],dtype=int).reshape(-1,3)])
            possible=np.vstack([possible,known,bits.astype(bool)])
        h=closure(table,possible)
        if h is not None:
            modes[law]=h
    require(modes,'impossible')
    return modes


def complete(modes):
    k=next(kind for kind in LAWS if kind in modes)
    f=modes[k]['fixed']
    m=(f==1)|((f<0)&((f<0).cumsum(1)<=(12-(f==1).sum(1))[:,None]))
    require((m.sum(1)==12).all(),'rows')
    return dict(kind=k,matrix=m.astype(int).tolist())


def request(x,y,old,method):
    a,d=aligned(x,y)
    n=len(x)
    saved={}
    hit=False
    if 'graph' in old and method in ('cache','incremental'):
        p=old['graph']['spec']
        hit=bool(np.all(d[old['n']:]==4-(a[old['n']:]==p.get('glyph',-1))))
    z=old['graph']['spec'] if hit else compact(a,d)
    if z:
        graph=old['graph'] if hit else emit(z)
        if method in ('incremental','cache'):
            saved=dict(n=n,graph=graph)
    else:
        state=old if 'modes' in old else {}
        blocks=[v for v in CAPS if v<=n] if method=='replay' else [n]
        for i in blocks:
            modes=extend(a[:i],d[:i],state)
            if i<n or method=='incremental':
                state=dict(n=i,modes=encode(modes))
        if method=='incremental':
            saved=state
        graph=emit(complete(modes))
    # All openings have positive raw changes. Other raw changes are positive too.
    # At least the openings match, so this is the exact fresh sign fit.
    sign=1 if y[0][0]==4 else -1
    reply=dict(graph=graph,sign=sign)
    store=canonical(saved)
    return json.loads(store),dict(reply=reply,sha=digest(canonical(reply)),hit=hit,
                   sent=len(canonical(reply)),stored=len(store) if saved else 0,orders=n)


def track(t,method,caps):
    values=[]
    state={}
    for n in caps:
        (state,v),fee=measure(request,t['x'][:n],t['y'][:n],state,method)
        values.append(dict(v,cost=fee))
    return values


def unit(t):
    turn=t['g']%4
    order=METHODS[turn:]+METHODS[:turn]
    data={}
    for tag,caps in [('stream',CAPS),('final',(32,))]:
        data[tag]={}
        for m in order:
            v=track(t,m,caps)
            data[tag][m]=v
        require(len({tuple(s['sha'] for s in x) for x in data[tag].values()})==1,'method equality')
    require(data['stream']['fresh'][-1]['sha']==data['final']['fresh'][0]['sha'],'final')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],order=order,**data)


def check(t,d,goal):
    require(d['sha']==t['sha'],'identity')
    def score():
        outcomes={}
        for tag in ('stream','final'):
            outcomes[tag]={}
            for m,v in d[tag].items():
                cpu=0
                seq=[]
                for z in v:
                    n=z['orders']
                    cpu+=z['cost']['cpu']
                    ok=eligible(t['cost'],10) and eligible(z['cost']) and cpu<=5
                    raw=z['reply']['graph']['raw']
                    sign=head(execute(raw,t['x'][:n]),t['y'][:n])
                    require(sign==z['reply']['sign'] and digest(canonical(z['reply']))==z['sha'],'head')
                    hits=int((sign*execute(raw,goal['x'])==goal['y']).sum()) if ok else 0
                    seq.append(dict(ok=ok,hits=hits,target=hits>=.95*5632))
                outcomes[tag][m]=seq
        return outcomes
    values,cost=measure(score)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cost=cost,**values)


if __name__=='__main__':
    tapes=read('tapes-rival')
    archive('service',lambda g,k:unit(tapes[g,k]))
    logs=read('service')
    goals=read('goals')
    archive('service-grade',lambda g,k:check(tapes[g,k],logs[g,k],goals[g,k]))
    scored=read('service-grade')
    for tag in ('stream','final'):
        for m in METHODS:
            rows=[z for x in logs.values() for z in x[tag][m]]
            scores=[z for x in scored.values() for z in x[tag][m]]
            print(tag,m,round(fsum(z['cost']['cpu'] for z in rows),6),sum(z['stored'] for z in rows),
                sum(z['sent'] for z in rows),sum(z['hit'] for z in rows),sum(z['target'] for z in scores),
                sum(not z['ok'] for z in scores))
