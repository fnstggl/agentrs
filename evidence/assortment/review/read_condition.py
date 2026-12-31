"""Independent conditional generation on the first two registered groups."""
from collections import Counter
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from . import read_proposal as p
else:
    import read_proposal as p

STAGES=('local','full','damped','uniform','identity')
ARMS=STAGES+tuple(s+'-paid' for s in STAGES[:-1])
GROUPS=(1013200,1013201)
check=p.check


def anchors(menu,t,obs):
    n=len(t)
    pair=np.empty((128,2),int)
    remaining=np.tile(obs,(128,1,1))
    profile=np.arange(128)
    case=np.arange(n)
    for i in range(2):
        vote=t.T[menu[i]]
        pay=(remaining[profile[:,None,None],case,vote]>0).sum(2)
        choice=menu[i,profile,pay.argmax(1)]
        pair[:,i]=choice
        remaining[profile[:,None],case,t[:,choice].T]-=1
    check(np.all(remaining.sum(2)==4),'partial size')
    return pair,remaining


def correct(weight,events,inputs,iterations):
    size,n,width=events.shape
    logmass=np.zeros((size,width))
    last=np.zeros_like(inputs)
    digests=[]
    def proportions(scores):
        p=np.exp(scores-scores.max(1)[:,None])
        return p/np.sum(p,axis=1)[:,None]
    hist=(events+8*np.arange(size*n).reshape(size,n,1)).ravel()
    for i in range(iterations):
        p0=proportions(logmass)
        frequency=np.repeat(p0,n,axis=0).ravel()
        cur=np.bincount(hist,weights=frequency,minlength=size*n*8).reshape(size,n,8)
        digests.append(p.sig(cur))
        if not i:
            original=cur
        r=np.log((inputs+.02)/(cur+.02))
        features=np.empty((size,n,8,8))
        for j,f in enumerate([inputs,cur,original,inputs-cur,r,(i+1)/4,last,1]):
            features[:,:,:,j]=f
        y=features.reshape(-1,8).dot(weight[:-24].reshape(8,24))
        last=r/4+np.tanh(y).dot(weight[-24:]).reshape(size,n,8)
        update=np.zeros_like(logmass)
        for q in range(n):
            update+=np.take_along_axis(last[:,q],events[:,q],axis=1)
        logmass+=update/np.sqrt(n)
    return proportions(logmass),digests


def reassignment(obs,t,allowed,theta,method,original):
    n=len(t)
    pair,raw=anchors(original,t,obs)
    residual=np.clip(raw[:,2:],0,None)
    target=residual/residual.sum(2)[:,:,None]
    if method=='full':
        target=np.tile(obs[2:]/6,(128,1,1))
    generator=np.random.default_rng([40871,n])
    options=np.flatnonzero(allowed)
    samples=options[generator.integers(len(options),size=(128,512))]
    inputs=t.T[samples].transpose(0,2,1)[:,2:]
    w=np.zeros(216) if method=='damped' else theta
    q,corrections=correct(w,inputs,target,0 if method=='uniform' else 4)
    check(np.isfinite(q).all() and np.max(abs(1.-q.sum(1)))<1e-12,'conditional sum')
    cdf=np.add.accumulate(q,axis=1)
    cdf[:,-1]=1.
    quantiles=p.variates(n)[0][:12288].reshape(12,128,8)[2:6]
    result=original.copy()
    for a in range(128):
        ids=np.searchsorted(cdf[a],quantiles[:,a],side='right')
        check(np.all(quantiles[:,a]>=np.r_[0.,cdf[a]][ids]) and
              np.all(quantiles[:,a]<cdf[a,ids]),'local quantiles')
        result[2:6,a]=samples[a,ids]
    row=dict(overdraw=int((raw.min(axis=(1,2))<0).sum()),anchors=pair.tolist(),
             samples=p.sig(samples,'<u2'),conditional=p.sig(q),corrections=corrections)
    return result,row,pair,raw


def build(obs,t,b,mode,theta,method,original,base):
    menu,detail,pair,raw=reassignment(obs,t,b,theta,method,original)
    bank,hits,steps,accepted=p.profile_bank(t,obs,menu)
    locked=base['log']
    log={k:locked[k] for k in ('parameters','eligible','forecast','effective',
        'mass','quantiles','sampled','estimate','common')}
    log.update(detail)
    log.update(updates=steps,offers=bank.astype('<u2').tobytes().hex(),hits=hits.tolist(),
        unique=len(set(map(tuple,np.sort(bank,axis=1)))),tried=12288,issued=16384,conditional_bank=65536)
    for i in (0,1,*range(6,12)):
        check(steps[i][0]==locked['updates'][i][0],'unchanged offer stream')
        if i<2: check(steps[i]==locked['updates'][i],'unmodified anchor')
    return dict(log=log,bank=bank,hits=hits,counts=p.counts(p.reference(mode),bank),
                estimate=base['estimate'],accepted=accepted,overdraw=raw<0,anchor=pair,
                modifications=int((menu!=original).sum()))


def bill(arm,shared,own):
    r=arm['work']
    check(r['shared']==shared and r['proposal']==own,'billing source')
    timing=['shared','proposal','selection']
    for a in [arm['cost'],*(r[t] for t in timing)]:p.clocks(a)
    for k in ('cpu','wall','kib'):
        prices=[r[t][k] for t in timing]
        check(arm['cost'][k]>=(max(prices) if k=='kib' else sum(prices)),'total bill')
    return {k:x for k,x in r.items() if k not in timing}


def prefix(t,release,prior,n,theta,report):
    x,y=t['x'][:n],t['y'][:n]
    tag='-cold' if n==32 else ''
    arms={k:release['arms'][k+tag] for k in ARMS}
    obs,tbl,b,k,direct=p.observations(x,y)
    seal=p.key([x,y])
    old=prior['arms']['learned'+tag]
    check(old['prefix']==seal,'old prefix')
    report.update(prefixes=1,shortcut=int(direct is not None),replay=1)
    if direct is None:
        base=p.propose(obs,tbl,b,k,theta,'learned')
        original,_,_=p.inverse(base['p'],n)
        for f,v in base['log'].items():
            check(old['work'][f]==v,('prior',f))
        made={}
        for m in STAGES:
            v=build(obs,tbl,b,k,theta,m,original,base)
            made[m]=v
            report.update(issued=16384,tried=12288,conditional_weights=65536,
                          corrections=len(v['log']['corrections']),profiles=128)
            if m=='local':
                clipped=v['overdraw']
                report.update(provisional_pairs=128,clipped_orders=int(clipped.any(2).sum()),
                              overdrawn=int(clipped.any((1,2)).sum()))
            if m!='identity':
                changed=v['anchor']!=v['bank'][:,:2]
                report[m+'_modified_draws']+=v['modifications']
                report[m+'_anchors_changed']+=int(changed.sum())
                report[m+'_pairs_changed']+=int(changed.any(1).sum())
                report[m+'_sum_paid_max']+=int(v['hits'].max())
                report[m+'_perfect']+=int(v['hits'].max()==6*n)
                compare=int(v['hits'].max())-int(base['hits'].max())
                report[m+'_higher']+=int(compare>0)
                report[m+'_lower']+=int(compare<0)
                report[m+'_strict_improvements']+=v['accepted']
        check(made['local']['log']==made['identity']['log'],'bank replay')
        report['old_sum_paid_max']+=int(base['hits'].max())
        report['old_perfect']+=int(base['hits'].max()==6*n)
    common=arms['local']['work']['shared']
    for label,record in arms.items():
        check(record['prefix']==seal and record['sha']==p.key(record['raw'].encode()) and
            len(record['raw'].encode())==record['bytes'],'artifact lock')
        m=label.split('-')[0]
        log=bill(record,common,arms[m]['work']['proposal'])
        if direct is not None:
            check(log=={'common':True} and record['spec']==direct,'common')
        else:
            rule='paid' if label.endswith('-paid') else 'forecast'
            u=made[m]
            idx,gain=p.choose(u,u,rule)
            expect=dict(u['log'],rule=rule,choice=idx,gain=gain,forecast_source=u['log']['estimate'])
            check(set(log)==set(expect),'decision fields')
            for key,value in expect.items():
                check(log[key]==value,(label,key))
            check(record['spec']==[k,p.ranks()[0][u['bank'][idx]].tolist()],'picked')
            if label=='local':
                check(log['forecast_source']==old['work']['forecast_source'],'unchanged forecast')
                report.update(selected_anchor_changed=int((u['anchor'][idx]!=u['bank'][idx,:2]).any()),
                              selected_overdraw=int(u['overdraw'][idx].any()),
                              selected_vs_prior_changed=int(not p.same_profile(record,old)))
            if label in ('full','uniform','damped'):
                report[label+'_diff_vs_local']+=int(not p.same_profile(arms['local'],record))
        report.update(releases=1,over_fit_cap=int(record['cost']['cpu']>5 or record['cost']['kib']>512*1024))
    check(arms['identity']['raw']==arms['local']['raw'],'artifact replay')


def audit(root,states,buyers):
    weights={h:p.parameters(root,states,h)['learned'] for h in range(2)}
    reports={}
    for name in buyers:
        stream=[]
        for file in ('buy','condition','proposal'):
            rows=p.read(root,file+'-'+name)
            stream.append([record for record in rows if record['g'] in GROUPS])
            check([(r['g'],r['k']) for r in stream[-1]]==[(g,k) for g in GROUPS for k in p.TYPES],'unit IDs')
        for t,model,prior in zip(*stream,strict=True):
            check(t['sha']==prior['sha']==model['sha']==p.key([t['x'],t['y']]),'paid record')
            check(model['audit']=='local' and set(model['arms'])=={u+tag for tag in ('','-cold') for u in ARMS},
                  'arm roster')
            for n in [16,32]:
                target=reports.setdefault(name+'/'+str(n),Counter())
                try:
                    prefix(t,model,prior,n,weights[t['g']-GROUPS[0]],target)
                except Exception as exc:
                    raise ValueError((name,t['g'],t['k'],n)) from exc
    return dict(groups=GROUPS,summary=reports)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('assortment'))
    ap.add_argument('--states',type=Path,default=Path('work/.cache/assortment/checks'))
    ap.add_argument('--buyers',nargs='+',default=('pairs','rival','wide','plain','breadth'))
    opts=ap.parse_args()
    print(json.dumps(audit(opts.root,opts.states,opts.buyers),sort_keys=True,separators=(',',':')))
