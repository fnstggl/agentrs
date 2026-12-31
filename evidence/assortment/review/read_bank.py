"""Examine already generated proposal banks. Future outcomes are used only for diagnostic readback."""
import json
from collections import Counter,defaultdict
import numpy as np

if __package__:
    from . import read_rival as rr
    from .read_tapes import args,archive,check,display,eligible,goals,sha,tally,verify,weights
else:
    import read_rival as rr
    from read_tapes import args,archive,check,display,eligible,goals,sha,tally,verify,weights

BANKS=('flat','ratio','zero','early','middle','learned','swap','identity')
LINK={m:(m,m,'forecast') for m in BANKS}
LINK.update({m+'-paid':(m,m,'paid') for m in BANKS[:-1]})
LINK.update({'fixed-learned':('ratio','learned','forecast'),
             'learned-fixed':('learned','ratio','forecast')})


def costs(v,base,src):
    w=v['work']
    check(w['shared']==base['shared'] and w['proposal']==base['proposal'])
    terms=[w['shared'],w['proposal'],w['selection']]
    if src is not base:
        check(w['extra']==src['proposal'])
        terms.append(w['extra'])
    else:
        check('extra' not in w)
    eligible(*terms)
    for metric in ('cpu','wall'):
        check(v['cost'][metric]>=sum(t[metric] for t in terms))
    check(v['cost']['kib']>=max(t['kib'] for t in terms))


def variants(meta,table,evidence,allow,qhash):
    n=len(evidence)
    bank=np.frombuffer(bytes.fromhex(meta['offers']),'<u2').reshape(128,6)
    check(np.max(bank)<rr.K and allow[bank].all())
    check(meta['quantiles']==qhash and meta['tried']==12288)
    check(meta['eligible']==allow.sum() and 1-1e-8<=meta['effective']<=allow.sum()+1e-8)
    check(meta['unique']==len(np.unique(np.sort(bank,axis=1),axis=0)))
    check(len(meta['updates'])==12)
    for i in range(6):
        check(sha(bank[:,i].tobytes())==meta['updates'][6+i][2],'terminal update')
    count=np.eye(8,dtype='i2')[table[:,bank]].sum(axis=2)
    hits=np.minimum(evidence[:,None,:],count[:n]).sum(axis=(0,2))
    check(meta['hits']==hits.tolist())
    return bank,hits,count


def released(m,v,w,src,bank,hits):
    name,other,rule=LINK[m]
    log=v['work']
    changes={'rule','choice','gain','forecast_source','extra','selection'}
    check({k:p for k,p in w.items() if k not in changes}==
          {k:p for k,p in log.items() if k not in changes})
    check(log['forecast_source']==src['estimate'] and log['rule']==rule)
    i=log['choice']
    check(type(i) is int and 0<=i<128 and hits[i]==hits.max())
    if rule=='paid':
        check(i==hits.argmax() and log['gain'] is None)
    else:
        check(len(bytes.fromhex(log['gain']))==32)
    check(v['spec'][1]==rr.P[bank[i]].tolist(),'nominated ranking')
    return i


def diagnostic(forecast,count,t,y,h,n):
    # Separately fit a rotation for every retained candidate, using only the actual paid prefix.
    losses=[np.abs(display(count[:n],z)-np.asarray(t['y'][:n])[:,None,:]).sum((0,2))
            for z in range(8)]
    head=np.argmin(losses,axis=0)
    raw=forecast.astype('i2')
    index=((np.arange(8)-head[:,None])%8)[None]
    final=np.take_along_axis(raw,index,axis=2)
    overlap=np.minimum(final,display(y,h)[:,None,:]).sum((0,2))
    return head,overlap,np.min(losses,axis=0)


def audit(root,d):
    roster=Counter()
    summary=defaultdict(Counter)
    seals=[]
    for t,f,gr,cov in zip(*(archive(root,k+'-'+d) for k in ('buy','proposal','grade-proposal','coverage'))):
        verify(d,t)
        check(t['sha']==f['sha']==gr['sha']==cov['sha'])
        check(set(cov['arms'])=={m+s for m in BANKS[:-1] for s in ('','-cold')})
        mode,y=rr.registered(t)
        tab=rr.choices(t['x'])[mode]
        check(set(f['arms'])=={a+s for a in LINK for s in ('','-cold')})
        spec,shift=weights(t['g'],t['k'])
        x=goals(t['g'])
        gold=tally(spec,x)[:,-1]
        for n,tail in ((16,''),(32,'-cold')):
            v={a:f['arms'][a+tail] for a in LINK}
            logs={a:r['work'] for a,r in v.items()}
            check(all(q['shared']==logs['flat']['shared'] for q in logs.values()))
            check(v['learned']['raw']==v['identity']['raw'])
            check(all(z==logs['identity'][k] for k,z in logs['learned'].items()
                      if k not in ('selection','proposal')))
            allow=np.all(np.take_along_axis(y[:n],tab[:n],axis=1)>0,axis=0)
            direct=not mode and (y[:n].max(axis=1)==6).all() and allow.any()
            for a,(m,o,r) in LINK.items():
                check(v[a]['spec'][0]==mode and logs[a]['common']==direct)
                costs(v[a],logs[m],logs[o])
            roster['releases']+=len(v)
            if direct:
                check(all(z['spec']==[0,[rr.P[allow.argmax()].tolist()]*6] for z in v.values()))
                for m in BANKS[:-1]:
                    check(cov['arms'][m+tail]==dict(common=True,quality=gr['arms'][m+tail][str(n)]['q']))
                    roster['common_coverage']+=1
                roster['common_prefixes']+=1
                continue
            roster['search_prefixes']+=1
            rng=np.random.default_rng([664891,n])
            qhash=sha(rng.random(128*8*12+512).astype('<f8').tobytes())
            for source in BANKS:
                bank,hits,count=variants(logs[source],tab,y[:n],allow,qhash)
                roster['banks']+=1
                roster['programs']+=128
                roster['rank_offers']+=logs[source]['tried']
                chosen={a:released(a,v[a],logs[source],logs[o],bank,hits)
                        for a,(m,o,rule) in LINK.items() if m==source}
                roster['unique_best']+=int((hits==hits.max()).sum()==1)
                # No feedback to the selection. Test every retained candidate on the field.
                fresh=rr.unpack(rr.histogram(x,mode,bank))
                for horizon in ((16,32) if n==16 else (32,)):
                    head,overlap,loss=diagnostic(fresh,count,t,gold,shift,horizon)
                    if horizon==n and source!='identity':
                        diag=dict(best=int(overlap.argmax()),choice=chosen[source],votes=overlap.tolist(),
                                  perfect_paid=int((loss==0).sum()),heads=sha(head.astype('u1').tobytes()),common=False)
                        check(cov['arms'][source+tail]==diag,'coverage')
                        roster['coverage_programs']+=128
                    seals.append(sha(np.stack((hits,head,overlap)).astype('<i4').tobytes()))
                    roster['candidate_heads']+=128
                    for a,i in chosen.items():
                        z=gr['arms'][a+tail][str(horizon)]
                        check(z['head']==head[i] and overlap[i]==sum(z['strata']))
                    if source in ('learned','ratio'):
                        cell=summary[f"{t['k']} {n}/{horizon} {source}"]
                        cell['paid']+=int(overlap[hits.argmax()])
                        cell['forecast']+=int(overlap[chosen[source]])
                        cell['different_indices']+=int(chosen[source]!=hits.argmax())
                        cell['best_paid_tie']+=int(overlap[hits==hits.max()].max())
                        cell['best_bank']+=int(overlap.max())
                        cell['bank_perfect']+=int(overlap.max()==1536)
    return dict(counts=dict(roster),changed={k:dict(v) for k,v in sorted(summary.items())},
                grade_seal=sha(seals))


if __name__=='__main__':
    options=args()
    print(json.dumps({d:audit(options.root,d) for d in options.schedules},indent=2,sort_keys=True))
