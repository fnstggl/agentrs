"""Audit the cold-screen choices on known paid pilots without generating new observations."""
from collections import Counter
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from .read_world import HERE,archive,ols,require,sha,signal
    from .read_tape import verify,FIXED
    from .read_static import PERMS,assignment,check_logs,losses,static,table
else:
    from read_world import HERE,archive,ols,require,sha,signal
    from read_tape import verify,FIXED
    from read_static import PERMS,assignment,check_logs,losses,static,table


METHODS=('old','consensus','minimum','identity','random','library','reheat','reheat-minimum')


def verify_base(t,r,n,stats):
    tag='-cold' if n==32 else ''
    slots={k:r['arms'][k+tag]for k in METHODS}
    x=t['x'][:n]
    y=t['y'][:n]
    optimum=static(x,y)
    error,winner,ties=optimum
    stats.update(static_trials=120,ties=int(ties>1),stopped=int(error<1.75*6*n))
    require(slots['identity']['work']==slots['consensus']['work'])
    require(slots['identity']['raw']==slots['consensus']['raw'])
    require(slots['old']['work']==dict(evaluations=1))
    for method,params,seed in (
          ('consensus',(14,5200,0),862491),('reheat',(20,6600,1),862492),
          ('random',(14,5200,2),710025+n),('library',(14,2600,2),710024)):
        a=slots[method]
        w=a['work']
        chains,steps,style=params
        require((w['chains'],w['steps'],w['style'],w['seed'])==(*params,seed))
        check_logs(x,y,w,optimum)
        adjusted=[row[0]+(-42 if j==0 else 0 if j<=chains else 4)for j,row in enumerate(w['logs'])]
        pick=w['index']
        selected=[(pick,a['s'])]
        if style==2:
            require(abs(adjusted[pick]-min(adjusted))<1e-7)
            require(w['orders']==n*w['evaluations'])
        else:
            other=slots['minimum' if not style else 'reheat-minimum']
            require(other['work']==w and other['s']==w['minimum'])
            first=w['first']
            require(adjusted[first]-min(adjusted)<1e-7)
            ids=w['candidates']
            require(1<=len(ids)==len(set(ids))==len(w['risk'])<=16 and first==ids[0])
            require(all(0<=i<len(adjusted)for i in ids))
            require([adjusted[i]for i in ids]==sorted(adjusted[i]for i in ids))
            require(pick==ids[int(np.argmin(w['risk']))])
            stats['medoid_changed']+=int(pick!=first)
            selected.append((first,other['s']))
        for j,s in selected:
            require(0<=j<len(w['logs']))
            if not j:
                require(assignment(s)==winner)
            else:
                require(s[0]==(2 if j<=chains else 3))
            paid=signal(s,x)[0]
            actual=float(losses(paid,y)[0][0])
            gap=abs(actual-w['logs'][j][0])
            stats['max_sse_error']=max(stats['max_sse_error'],gap)
            stats['checked']+=1
            require(gap<1e-7,'selected objective')
    return optimum


def rival_static(x,y):
    """Closed-box fit. Search all faces and the unrestricted interior."""
    feature=table()[:,np.asarray(x).ravel()%1024]
    y=np.ravel(y)
    z=feature.astype('f8')
    sign=1 if y[11]>y[:11].mean() else -1
    y=y*sign
    xc=z-z.mean(axis=1)[:,None]
    g=xc@(y-y.mean())/(xc*xc).sum(axis=1)
    b=y.mean()-z.mean(axis=1)*g
    options=[(g,b)]
    for slope in (.85,1.15):
        options.append((np.full_like(g,slope),np.clip(y.mean()-z.mean(1)*slope,-2,2)))
    for bias in (-2.,2.):
        options.append((np.clip((z@(y-bias))/(z*z).sum(1),.85,1.15),np.full_like(b,bias)))
    costs=[]
    for u,v in options:
        good=(u>=.85)&(u<=1.15)&(abs(v)<=2)
        costs.append(np.where(good,((z*u[:,None]+v[:,None]-y)**2).sum(1),np.inf))
    scores=np.stack(costs)
    loss=scores.min()
    rows=np.flatnonzero(scores.min(0)<=loss+1e-9)
    i=int(rows[0])
    u,v=options[int(scores[:,i].argmin())]
    return float(loss),i,len(rows),float(u[i]*sign),float(v[i]*sign)


def verify_challenge(t,r,c,n,stats):
    x=t['x'][:n]
    y=t['y'][:n]
    tag='-cold' if n==32 else ''
    a,p=[c['arms'][m+tag]for m in ('projection','peak')]
    w=a['work']
    require(p['work']==w)
    fallback=any(len(set(cmd//1024 for cmd in row))>1 for row in x)
    fallback=fallback or len({row[0]//1024 for row in x[2:]})<8
    if fallback:
        require(w['fallback'])
        other=r['arms']['consensus'+tag]
        for v in (a,p):
            require(dict(v,work=other['work'],cost=other['cost'])==other)
            require(all(v['cost'][k]>=h for k,h in other['cost'].items()))
        stats['fallback']+=1
        return ['fallback',other['sha']]
    require(p['s']==w['peak'])
    value,idx,ties,gain,bias=rival_static(x,y)
    require(abs(value-w['static_sse'])<1.e-7)
    require(w['static_profiles']==120)
    stats['specialized_trials']+=120
    if value<1.32*6*n:
        require(a['s']==p['s'] and assignment(a['s'])==idx)
        stats['static_rival']+=1
    else:
        require(a['s'][0]>=2 and p['s'][0]>=2)
        z=signal(a['s'],x)[0]
        slope,b=ols(z,y)
        sse=float(((slope*z+b-np.array(y))**2).sum())
        require(abs(sse-w['output_sse'])<1.e-7)
        require(0<=w['medoid']<=w['refined']<=1)
        stats['specialist']+=1
    return [round(value,8),idx,ties]


def rival_events(t,stats):
    active=False
    trials=0
    counts=np.zeros(8,int)
    for n,(e,w,q) in enumerate(zip(t['events'],t['x'],t['seals'])):
        require(e['n']==n and e['before']==q and len(e['forecast'])==6)
        require(all(t//1024==w[0]//1024 for t in w))
        require(np.all(np.asarray(e['counts'])>=counts))
        counts=np.asarray(e['counts'])
        if n<2:
            require(e['rule']=='opening')
            require(e['forecast']==[sum(t['y'][0])/6 if n else 0.]*6)
        else:
            if n>=4 and n<=7 and not active:
                err,i,ties,g,b=rival_static(t['x'][:n],t['y'][:n])
                trials+=120
                active=err<1.15*n*6
                if active:
                    stats["buyer_static_initial_ties"]+=int(ties>1)
            if active:
                require(e['rule']=='static' and w[0]//1024==(n-2)%8)
                # Refit the frozen assignment, including later measurements.
                z=table()[i,np.asarray(t['x'][:n])%1024].astype('f8')
                y=np.asarray(t['y'][:n])
                slope,a=ols(z.astype('i8'),y)
                g=np.copysign(np.clip(abs(slope),.85,1.15),g)
                a=np.clip((y-z*g).mean(),-2,2)
                g=np.copysign(np.clip(abs(((y-a)*z).sum()/(z*z).sum()),.85,1.15),g)
                value=table()[i,np.asarray(w)%1024]*g+a
                require(np.max(abs(value-e['forecast']))<1e-7)
                stats['static_forecasts']+=1
            else:
                require(e['rule']=='separate' and (n>=10 or w[0]//1024==n-2))
                stats['dynamic_forecasts_given']+=1
        require(counts[0]==trials)
    stats['buyer_static_trials']+=trials
    names=('static_profiles','local_contexts','local_ticks','survey_scores','command_candidates',
           'pair_scores','predictions','static_ticks')
    require(dict(zip(names,counts.tolist()))==t['work'])


def check(root,buyer):
    from_archive=[archive(root,stage+'-'+buyer)for stage in ('buy','base','challenge')]
    stats=Counter()
    trace=[]
    for t,r,c in zip(*from_archive,strict=True):
        verify(t,buyer)
        require(t['sha']==r['sha']==c['sha'])
        require(set(r['arms'])=={m+s for m in METHODS for s in ('','-cold')})
        require(set(c['arms'])=={m+s for m in ('projection','peak') for s in ('','-cold')})
        for n in (16,32):
            value,i,k=verify_base(t,r,n,stats)
            rival=verify_challenge(t,r,c,n,stats)
            trace.append([t['g'],t['k'],n,round(value,8),i,k,rival])
        if buyer=='rival':
            rival_events(t,stats)
    return dict(stats=stats,digest=sha(trace))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='*',default=(*FIXED,'active','rival'))
    a=p.parse_args()
    print(json.dumps({b:check(a.root,b)for b in a.buyers},indent=2,sort_keys=True))
