"""Cumulative repeated service. Shared setup, binding and receipts are charged per method."""
import numpy as np
from . import grade,edits,train,credit,search,host
from .records import require,read,archive,total,eligible,measure,digest,canonical,FIRST

METHODS=('fresh','cache','increment','warm','erase','frozen')
DEADLINES=(16,20,24,32)


def setup(h,anchor):
    p=train.load(h,100)
    table=anchor['spec'][1]
    menu=np.vstack([edits.SINGLES,edits.PAIRS])
    storage=menu.nbytes+sum(x.nbytes for x in p.values())+len(canonical(table))
    return (p,table,menu,storage)


def encode(m,n,raw,tally,j,head):
    keep=m in ('cache','increment','warm','erase')
    counts=m in ('increment','warm','erase')
    r=raw.tobytes() if keep and raw is not None else b''
    a=tally.astype('<i4').tobytes() if counts and tally is not None else b''
    index=j if m in ('warm','frozen') else 0
    offset=head if m=='warm' else 0
    return n,r,a,index,offset


def release(common,m,x,y,state):
    prior,table,menu,storage=common
    n=len(x)
    last,prev,cached,idx,head=state
    _,_,_,data=search.start(x,y)
    prior_raw=np.frombuffer(prev,np.int8).reshape(len(menu),last) if prev else None
    old=np.frombuffer(cached,'<i4').reshape(len(menu),7) if cached else None
    bypass=data['direct']
    skip=None
    rebuilt=0
    raw=counts=None
    j=0
    if m=='frozen' and last:
        j=idx
        skip='body'
    elif not bypass:
        base=last if prior_raw is not None else 0
        rebuilt=n-base
        z=edits.simulate(np.array(table)[None,None],menu[None],np.array(x[base:])[None])[0]
        raw=np.hstack([prior_raw,z]) if base else z
        a=base if old is not None else 0
        residual=(np.array(y[a:])-raw[:,a:])%7
        counts=np.stack([(residual==k).sum(1)for k in range(7)],axis=1)
        if old is not None:
            counts+=old
        rotations=counts.argmax(1)
        if old is not None and m in ('warm','erase'):
            previous=head if m=='warm' else int(old[0].argmax())
            if np.array_equal((z[idx]+previous)%7,y[last:]):
                skip='matches'
                j=idx
        if skip is None:
            forecast=(raw+rotations[:,None])%7
            f=credit.describe(menu[None],forecast[None],np.array(y)[None])
            gain=credit.estimates(prior,f,menu[None])['learned']
            j=int(credit.choose(gain)[0])
    else:
        skip='literal'
    v=edits.emit([menu[j].tolist(),table])
    offset=int(rotations[j]) if raw is not None else 0
    nxt=encode(m,n,raw,counts,j,offset)
    seal=digest(bytes([n,nxt[4]])+nxt[3].to_bytes(2,'little')+nxt[1]+nxt[2])
    return v,nxt,dict(index=j,skip=skip,recomputed=rebuilt,seal=seal,
                      retained=storage+4+len(nxt[1])+len(nxt[2]))


def unit(t,anchor,ref):
    g,k=t['g'],t['k']
    goals=host.goals(g,k)
    require(anchor['prefix']==digest(canonical([t['x'][:16],t['y'][:16]])),'parent')
    common,prior=measure(setup,g-FIRST,anchor)
    initial=total(anchor['cost'],prior)
    states={m:(0,b'',b'',0,0) for m in METHODS}
    spent={m:[] for m in METHODS}
    steps={}
    for n in DEADLINES:
        row={}
        for m in METHODS:
            x,y=t['x'][:n],t['y'][:n]
            (v,state,log),bill=measure(release,common,m,x,y,states[m])
            states[m]=state
            cost=total(initial,bill) if n==16 else bill
            r=grade.one(t,dict(v,cost=cost),n,goals)
            spent[m].extend([cost,r['fee']])
            cumulative=total(*spent[m])
            r['ok']=r['ok'] and eligible(cumulative,20)
            if not r['ok']:
                r['q']=0.
            if m in ('cache','increment') or (n==16 and m!='fresh'):
                require(r['artifact']==row['fresh']['score']['artifact'],'cache disagreement')
            if n==16:
                require(v['raw']==ref['raw'],'prefix calibration')
            if m=='warm' and state[1]:
                require(state[4]==r['head'],'stored offset')
            row[m]=dict(charge=cost,body=bill,cumulative=cumulative,score=r,work=log)
        steps[n]=row
    final=total(initial,steps[32]['fresh']['charge'],steps[32]['fresh']['score']['fee'])
    return dict(g=g,k=k,sha=t['sha'],anchor=anchor['sha'],initial=initial,prior=prior,steps=steps,
                final=final,single_ok=eligible(final) and t['ok'])


if __name__=='__main__':
    t,a,v=[read(s+'-pulse')for s in ('buy','challenge','contact')]
    archive('service',lambda g,k:unit(t[g,k],a[g,k]['arms']['medoid'],v[g,k]['arms']['learned']))
