"""Audit exposed conditional decisions without loading training data or model parameters."""
from collections import Counter, defaultdict
import json
import numpy as np
if __package__:
    from . import read_bank as rb, read_rival as rr
    from .read_tapes import archive,args,check,goals,sha,tally,verify,weights
else:
    import read_bank as rb, read_rival as rr
    from read_tapes import archive,args,check,goals,sha,tally,verify,weights

BANKS=('local','full','uniform','damped','identity')
METHODS=BANKS+tuple(s+'-paid' for s in BANKS[:-1])
SHARED=('quantiles','sampled','eligible','mass','estimate','effective','parameters','forecast')


def seal(x,dtype='<f8'):
    return sha(np.asarray(x,dtype=dtype).tobytes())


def residual(table,y,w,old):
    # Two incumbent contributions are recoverable before replacements.
    check(w['updates'][:2]==old['updates'][:2])
    anchors=np.array(w['anchors'])
    check(anchors.shape==(128,2) and anchors.dtype.kind=='i' and anchors.min()>=0 and anchors.max()<rr.K)
    n=len(y)
    demand=np.broadcast_to(y,(128,n,8)).copy()
    for j in (0,1):
        ids=anchors[:,j]
        check(seal(ids,'<u2')==old['updates'][j][2])
        demand[np.arange(128)[:,None],np.arange(n),table[:n,ids].T]-=1
    check((demand.sum(-1)==4).all())
    check(int(np.any(demand<0,axis=(1,2)).sum())==w['overdraw'])
    return demand


def controls(table,observed,idx,draws,kind,w):
    # The fixed damped law has an analytic update. It needs no learned checkpoints.
    n=observed.shape[1]
    r=observed[:,2:].clip(min=0)
    normalized=r/r.sum(2,keepdims=True)
    rank=table[2:n,idx].transpose(1,0,2).copy()
    grid=rank+8*np.arange(128*(n-2)).reshape(128,n-2,1)
    z=np.zeros((128,512))
    trace=[]
    q=np.full_like(z,1./512)
    if kind=='damped':
        for _ in range(4):
            p=np.broadcast_to(q[:,None],grid.shape)
            f=np.bincount(grid.ravel(),weights=p.ravel(),minlength=128*(n-2)*8).reshape(r.shape)
            trace.append(seal(f))
            correction=.25*np.log((normalized+.02)/(f+.02))
            z+=correction.ravel()[grid].sum(1)/np.sqrt(n-2)
            u=np.exp(z-z.max(1)[:,None])
            q=u/u.sum(1)[:,None]
    check(trace==w['corrections'] and seal(q)==w['conditional'],'residual forecast')
    cdf=np.cumsum(q,axis=1)
    cdf[:,-1]=1.
    rem=observed.copy()
    for j in range(2,6):
        ticket=np.array([np.searchsorted(v,r,side='right') for v,r in zip(cdf,draws[j])])
        menu=np.take_along_axis(idx,ticket,axis=1)
        effects=table[:n,menu].transpose(1,0,2).copy()
        score=(np.take_along_axis(rem,effects,axis=2)>0).sum(axis=1)
        k=score.argmax(1)
        pos=np.arange(128)
        chosen=menu[pos,k]
        receipt=[seal(menu,'<u2'),seal(score,'u1'),seal(chosen,'<u2')]
        check(receipt==w['updates'][j],'middle choice')
        rem[pos[:,None],np.arange(n),table[:n,chosen].T]-=1


def outcome(row,m,n,choice,head,values):
    grade=row['arms'][m][str(n)]
    check(grade['head']==head[choice] and sum(grade['strata'])==values[choice])


def paired(metadata,baseline,allow,identities):
    for k in SHARED:
        check(metadata[k]==baseline[k],k)
    check(metadata['samples']==seal(identities,'<u2') and metadata['conditional_bank']==128*512)
    check(metadata['issued']==16384 and metadata['tried']==12288)
    check(metadata['forecast_source']==baseline['estimate'])
    check(metadata['rule']=='forecast' and len(bytes.fromhex(metadata['gain']))==32)
    check(len(bytes.fromhex(metadata['conditional']))==32)
    check(allow[np.array(metadata['anchors'])].all())
    check(metadata['updates'][:2]==baseline['updates'][:2])
    for j in range(6,12):
        check(metadata['updates'][j][0]==baseline['updates'][j][0])


def audit(root,buyer):
    counts=Counter()
    cells=defaultdict(Counter)
    receipts=[]
    sources=['buy','condition','grade-condition','proposal','grade-proposal']
    for t,row,grades,before,previous in zip(*(archive(root,s+'-'+buyer) for s in sources)):
        check(all(z['sha']==t['sha'] for z in (row,grades,before,previous)))
        verify(buyer,t)
        mode,y=rr.registered(t)
        table=rr.choices(t['x'])[mode]
        check(row['audit']=='local' and set(row['arms'])=={s+q for q in ('','-cold') for s in METHODS})
        spec,h=weights(t['g'],t['k'])
        x=goals(t['g'])
        gold=tally(spec,x)[:,-1]
        for n,suffix in ((16,''),(32,'-cold')):
            fields={k:row['arms'][k+suffix] for k in METHODS}
            baseline=before['arms']['learned'+suffix]
            old=baseline['work']
            meta={k:v['work'] for k,v in fields.items()}
            allow=np.all(np.take_along_axis(y[:n],table[:n],axis=1)>0,axis=0)
            direct=not mode and (y[:n].max(1)==6).all() and allow.any()
            check(fields['local']['raw']==fields['identity']['raw'])
            check(all(v==meta['identity'][k] for k,v in meta['local'].items()
                      if k not in ('proposal','selection')))
            counts['releases']+=len(METHODS)
            for m in METHODS:
                v=fields[m]
                a=m.split('-')[0]
                check(meta[m]['common']==old['common']==direct and v['spec'][0]==mode)
                check(meta[m]['shared']==meta['local']['shared'])
                rb.costs(v,meta[a],meta[a])
            if direct:
                check(all(z['spec']==[0,[rr.P[allow.argmax()].tolist()]*6] for z in fields.values()))
                counts['common_prefixes']+=1
                continue
            counts['search_prefixes']+=1
            ids=np.random.default_rng([40871,n]).choice(np.flatnonzero(allow),size=(128,512))
            rng=np.random.default_rng([664891,n])
            stream=rng.random((12,128,8))
            quantiles=seal(np.r_[stream.ravel(),rng.random(512)])
            rem=residual(table,y[:n],meta['local'],old)
            counts['anchor_pairs']+=128
            counts['overdrawn_pairs']+=meta['local']['overdraw']
            counts['clipped_orders']+=int((rem<0).any(axis=2).sum())
            for m in BANKS:
                w=meta[m]
                check(w['anchors']==meta['local']['anchors'] and w['overdraw']==meta['local']['overdraw'])
                paired(w,old,allow,ids)
                if m in ('damped','uniform'):
                    controls(table,rem,ids,stream,m,w)
                    counts['middle_checks']+=4*128
                else:
                    check(len(w['corrections'])==4 and w['corrections'][0]==meta['damped']['corrections'][0])
                bank,hits,observed=rb.variants(w,table,y[:n],allow,quantiles)
                winner=w['choice']
                check(0<=winner<128 and hits[winner]==hits.max())
                check(fields[m]['spec']==[mode,rr.P[bank[winner]].tolist()])
                counts['banks']+=1
                counts['programs']+=128
                if m!='identity':
                    other=meta[m+'-paid']
                    check(other['rule']=='paid' and other['gain'] is None and other['choice']==hits.argmax())
                    check(all(v==other[k] for k,v in w.items() if k not in ('rule','choice','gain','selection')))
                    check(fields[m+'-paid']['spec']==[mode,rr.P[bank[hits.argmax()]].tolist()])
                forecast=rr.unpack(rr.histogram(x,mode,bank))
                for end in ((16,32) if n==16 else (32,)):
                    head,q,loss=rb.diagnostic(forecast,observed,t,gold,h,end)
                    counts['heads']+=128
                    outcome(grades,m+suffix,end,winner,head,q)
                    receipts.append(sha(np.stack((head,q,hits,loss)).astype('<i4').tobytes()))
                    if m=='identity':
                        continue
                    outcome(grades,m+'-paid'+suffix,end,hits.argmax(),head,q)
                    if end!=n:
                        continue
                    z=cells[f"{t['k']} {n} {m}"]
                    z['forecast']+=int(q[winner])
                    z['paid']+=int(q[hits.argmax()])
                    z['best']+=int(q.max())
                    z['exact_support']+=int((loss==0).any())
                    z['perfect_field']+=int(q.max()==1536)
                    if m=='local':
                        z['baseline']=z['baseline']+sum(previous['arms']['learned'+suffix][str(end)]['strata'])
                        z['overdraw']+=int(w['overdraw'])
    return dict(counts=dict(counts),changed={k:dict(v) for k,v in cells.items()},seal=sha(receipts))


if __name__=='__main__':
    a=args()
    print(json.dumps({d:audit(a.root,d) for d in a.schedules},indent=2,sort_keys=True))
