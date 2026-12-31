"""Independent D01 and grade check, including every original cap and sign."""
import argparse
import json
from collections import Counter,defaultdict
from itertools import product,combinations_with_replacement
from pathlib import Path
import numpy as np
if __package__:
    from . import intensity_math as m,intensity_buy_read as buy
else:
    import intensity_math as m,intensity_buy_read as buy

check=m.check
BASIC=('best','flat','pool','raw','start','unguarded')
RIVAL=('peak','distilled')
LEARN=('live','initial','short','shift','repeat','pool-learn','restart','loss','random','library',
       'cut','sham','restore')
SCALE=('long','long-repeat','long-shift')


def matrix(f):
    return np.concatenate((np.ones((f.shape[0]*f.shape[1],1)),f.reshape(-1,2)),axis=1)


def refit(f,y,stats):
    D=matrix(f)
    y=np.ravel(y)
    check(len(y)==len(D),'calibration size')
    u,s,v=np.linalg.svd(D,full_matrices=False)
    use=s>s[0]*max(D.shape)*np.finfo(float).eps
    coef=v[use].T@((u[:,use].T@y)/s[use])
    # Also use the specified least-squares backend for the exact binary digest.
    h=np.linalg.lstsq(D,y,rcond=None)[0]
    gap=float(np.max(np.abs(h-coef)))
    check(gap<1e-7,'minimum norm coefficients')
    stats['max_head_gap']=max(stats['max_head_gap'],gap)
    stats['rank_deficient']+=int(not use.all())
    error=D@h-y
    return dict(h=h.tolist(),rows=len(y),sse=float(error@error)),coef


def squared(spec,x,y):
    D=matrix(m.emissions(spec,x))
    v=np.ravel(y)
    e=D@(np.linalg.pinv(D)@v)-v
    return float(e@e)


def nomination(log,x,y,wide):
    atoms=[[0,0]]+[[a,d] for a in range(1,4) for d in range(1,5)]
    family=buy.FAMILY.copy()
    if wide:
        family.extend([list(p) for p in combinations_with_replacement(atoms,2) if list(p) not in buy.FAMILY])
    layouts=family*(3 if wide else 6)
    flat=family[0]
    check(len(log['loss'])==len(layouts) and len(log['path'])==20,'initial fits')
    order=sorted(range(len(layouts)),key=log['loss'].__getitem__)
    selected=[j for i,j in enumerate(order) if i<6 or layouts[j]==flat]
    table=log['table']
    check(selected==[v['i'] for v in table] and table[0]['candidate']==log['raw'],'polish roster')
    base=squared(m.BASE,x,y)
    buy.near(base,log['base'])
    for row in table:
        for sp in (row['candidate'],row['sp']):
            check([axis[:2] for axis in sp]==layouts[row['i']],'candidate layout')
        buy.near(squared(row['sp'],x,y),row['loss'])
    def guarded(pool):
        top=min(pool,key=lambda t:t['loss'])
        return m.BASE if base-top['loss']<=24*160**2*np.log(np.size(y)) else top['sp']
    check(guarded(table)==log['best'] and
          guarded([v for v in table if layouts[v['i']]==flat])==log['flat'] and
          min(table,key=lambda t:t['loss'])['sp']==log['unguarded'],'guard')


def profile(spec,x,y):
    # Rival search constrains the two multipliers and offset. Enumerate
    # all faces with an independent minimum-norm projection on free axes.
    M=matrix(m.emissions(spec,x))
    v=np.ravel(y)
    lower=np.array([-240,.65,.65])
    upper=np.array([240,1.35,1.35])
    best=np.inf
    for face in product((0,1,-1),repeat=3):
        face=np.array(face)
        h=np.where(face==0,0.,np.where(face>0,upper,lower))
        free=face==0
        if free.any():
            h[free]=np.linalg.pinv(M[:,free])@(v-M@h)
        if np.all((lower<=h)&(h<=upper)):
            err=M@h-v
            best=min(best,float(err@err))
    return best/(2*160**2)


def rival_profile(log,arms,x,y):
    history=x>0
    recent=np.zeros_like(history)
    for shift in range(1,5):
        recent[:,shift:]|=history[:,:-shift]
    quiet=~(history|recent)
    blind=not np.any(history&recent)
    sign=1 if y[~quiet].mean()>=y[quiet].mean() else -1
    check(sign==log['sign'] and blind==log['isolated'] and
          log['families']==(7 if blind else 19),'rival')
    for name,spec in [('keep',m.BASE),('peak',arms['peak']['sp']),('chosen',arms['distilled']['sp'])]:
        buy.near(profile(spec,x,sign*y),log[name+'_loss'])


def budget(t,fit,stage):
    check(t['sha']==fit['sha']==m.sha([t['x'],t['y']]) and t['ok']==m.fee(t['cost']),'tape link')
    check(set(fit['logs'])=={'16','32'},'two caps')
    names={n for n in fit['arms'] if not n.endswith('-cold')}
    check(names and set(fit['arms'])==names|{k+'-cold' for k in names},'arm pairing')
    rosters=dict(fit=BASIC,rival=RIVAL,learn=LEARN,scale=SCALE)
    if stage in rosters:
        check(names==set(rosters[stage]),'competitors')
    for n,suffix in ((16,''),(32,'-cold')):
        log=fit['logs'][str(n)]
        a,b=t['x'][:n],t['y'][:n]
        check(log['prefix']==m.sha([a,b]),'prefix')
        m.fee(log['all'])
        arms={k:fit['arms'][k+suffix] for k in names}
        for tag,z in arms.items():
            m.fee(z['cost'])
            raw=m.bill(z['fit'],z['compile'])
            cost=m.bill(raw,fit['setup']) if 'setup' in fit else raw
            check(z['cost']==cost,'release fee')
            check(all(v<=log['all'][j]+1e-8 for j,v in raw.items()),'enclosing measurement')
            if stage in ('learn','scale'):
                check('setup' in fit and z['edit']==(tag if tag in ('cut','sham') else None),'setup')
                if tag in ('cut','sham','restore'):
                    check(arms['live']['fit']==z['fit'],'shared selection')
                    continue
                guard=log[tag]
                if tag=='pool-learn':
                    paths=guard['paths']
                    idx=min(range(len(paths)),key=lambda j:min(paths[j]['base'],paths[j]['updated']))
                    check(idx==guard['pick'],'pooled selection')
                    guard=paths[idx]
                if tag!='library':
                    check(guard['read']==log['prefix'],'editor access')
                base=squared(m.BASE,a,b)
                update=squared(guard['proposal'],a,b)
                buy.near([base,update],[guard['base'],guard['updated']])
                keep=base<=update+24*160**2*np.log(np.size(b))
                check(guard['keep']==keep and z['sp']==(m.BASE if keep else guard['proposal']),'guard')
        if stage=='fit':
            for key in ('family','broad'):
                nomination(log[key],a,b,key=='broad')
            for key in ('best','flat','raw','unguarded'):
                check(log['family'][key]==arms[key]['sp'] and
                      arms[key]['fit']==arms['best']['fit'],'family program')
            check(arms['pool']['sp']==log['broad']['best'] and arms['start']['sp']==m.BASE,'baselines')
        if stage=='rival':
            check(arms['peak']['fit']==arms['distilled']['fit'],'shared induction')
            rival_profile(log['work'],arms,np.asarray(a),np.asarray(b))


def quality(t,z,row,n,paid,f,truth,stats):
    x,y=t['x'][:n],t['y'][:n]
    head,indep=refit(paid[:n],y,stats)
    check(row['head']==head,'readout')
    v=head['h']
    forecast=f@v[1:]+v[0]
    err=np.abs(truth-forecast)
    hit=err<=160
    alternative=(np.abs((matrix(f)@indep).reshape(truth.shape)-truth)<=160)
    check(np.array_equal(hit,alternative),'SVD boundary')
    cost=m.bill(z['cost'],row['fee'])
    m.fee(row['execution'])
    ok=t['ok'] and m.fee(cost)
    expected=dict(artifact=z['sha'],prefix=m.sha([x,y]),head=head,ok=ok,
                  hits=int(hit.sum()),mae=float(err.mean()),first=int(hit[:64].sum()),
                  tail=int(hit[:,8:].sum()),q=int(hit.sum())/hit.size if ok else 0.,
                  mask=np.packbits(hit.ravel()).tobytes().hex(),
                  feature=m.sha(f.astype('<i4').tobytes()),prediction=m.sha(forecast.astype('<f8').tobytes()),
                  fee=row['fee'],execution=row['execution'])
    check(m.canonical(expected)==m.canonical(row),'outcome')
    stats['grades']+=1
    stats['failed']+=int(not ok)
    for k in ('kib','cpu'):
        stats['maximum_'+k]=max(stats['maximum_'+k],cost[k])
    return row['q']


def identity(sp):
    # Invariant to swapping axes or negating projection coefficients.
    return sorted((q,d,min(tuple(u),tuple(-i for i in u))) for q,d,u in sp)


def case(t,fit,grade,stage,stats):
    budget(t,fit,stage)
    dev,h=m.device(t['g'],t['k'])
    goal=m.goals(t['g'])
    target=m.expected(dev,h,goal)
    check(grade['sha']==t['sha'] and grade['goal']==m.sha(goal.astype('<i4').tobytes()) and
          grade['gold']==m.sha(target.astype('<f8').tobytes()),'hidden data')
    m.fee(grade['cost'])
    if stage=='fit':
        check(set(grade['extras'])=={'oracle'} and grade['extras']['oracle']['sp']==dev,'reference')
    else:
        check(not grade['extras'],'no reference')
    arms={**fit['arms'],**grade['extras']}
    check(set(grade['arms'])==set(arms) and not fit['arms'].keys()&grade['extras'].keys(),'grade coverage')
    scores={}
    cache={}
    for name,z in arms.items():
        m.fee(z['cost'])
        arm=name.removesuffix('-cold')
        edit=z.get('edit')
        if arm in ('cut','sham'):
            check(edit in (None,arm),'edit position')
            edit=arm
        m.validate(z,edit)
        sp=m.effective(z['sp'],edit)
        stats['releases']+=1
        for key in ('work','cells','nodes'):
            stats['maximum_'+key]=max(stats['maximum_'+key],z[key])
        if z['sha'] not in cache:
            cache[z['sha']]=m.replay(z,t['x'],goal,edit)
            stats['machines']+=1
        train,fresh=cache[z['sha']]
        reports=grade['arms'][name]
        cold=name.endswith('-cold')
        check(set(reports)==({'32'} if cold else {'16','32'}),'grade points')
        for p,g in reports.items():
            n=int(p)
            q=quality(t,z,g,n,train,fresh,target,stats)
            key='fresh' if cold else 'initial' if n==16 else 'frozen'
            layout=sorted(axis[:2] for axis in sp)==sorted(axis[:2] for axis in dev)
            no_lag=all(mode==0 for mode,_,_ in sp)
            scores[name.removesuffix('-cold'),key]=(q,layout,no_lag,identity(sp)==identity(dev))
    if 'cut' in arms:
        for tail in ('','-cold'):
            reference=arms['live'+tail]
            for name in ('sham','restore','cut'):
                k=name+tail
                v=arms[k]
                check(v['sp']==reference['sp'],'same pre-surgery data')
                if name=='restore' or not any(axis[0] for axis in reference['sp']):
                    check(v['raw']==reference['raw'],'restored bytes')
                if name!='cut':
                    for n,x in grade['arms'][k].items():
                        y=grade['arms']['live'+tail][n]
                        check(all(x[q]==y[q] for q in ('head','prediction','mask','feature')),'sham outputs')
            check(all(arms['cut'+tail][q]==arms['sham'+tail][q] for q in
                      ('nodes','cells','work')),'matched intervention')
    return scores


def fixed_ceiling(features,targets):
    # For one observable key, any real prediction covers targets in a
    # length-320 interval. A sorted sweep gives its exact maximum.
    groups=defaultdict(list)
    for key,y in zip(features.ravel(),targets.ravel(),strict=True):
        groups[key].append(y)
    total=0
    for group in groups.values():
        group.sort()
        left=best=0
        for j,item in enumerate(group):
            while item-group[left]>320:
                left+=1
            best=max(best,j-left+1)
        total+=best
    return total


def bounds():
    out=defaultdict(list)
    for g in range(611300,611308):
        x=m.goals(g)
        y=[]
        for k in ('Window','Motion'):
            f=m.expected(*m.device(g,k),x)
            y.append(f)
            out[k].append([fixed_ceiling(x,f),fixed_ceiling(np.minimum(x,4097-x),f)])
        out['pulse_conflicts'].append(int(np.count_nonzero(np.abs(y[0]-y[1])>320)))
    return dict(out)


def aggregate(data,limits):
    answer={}
    for law in m.LAW:
        v=[row for (_,k),row in data.items() if k==law]
        check(len(v)==8 and all(z.keys()==v[0].keys() for z in v),'group roster')
        fields={}
        for method,cap in sorted(v[0]):
            q=[z[method,cap][0] for z in v]
            structural=sum(z[method,cap][1] for z in v)
            exact=sum(z[method,cap][3] for z in v)
            if law in m.LAW[-2:]:
                for i,z in enumerate(v):
                    if z[method,cap][2]:
                        check(q[i]*2048<=limits[law][i][1],'no delay bound')
            fields.setdefault(method,{})[cap]=[int(sum(q)*2048),sum(a>=.9 for a in q),structural,exact]
        answer[law]=fields
    return answer


def run(root,stages,buyers):
    limits=bounds()
    stats={}
    results={}
    for stage in stages:
        measures=Counter()
        for name in buyers:
            data={}
            paid,fit,grade=[m.load(root,p+'-'+name) for p in ('buy',stage,'grade-'+stage)]
            for t,z,v in zip(paid,fit,grade,strict=True):
                try:
                    data[t['g'],t['k']]=case(t,z,v,stage,measures)
                except Exception as e:
                    raise ValueError((stage,name,t['g'],t['k'])) from e
            replay_path=root/('replay-'+name+'.json.gz')
            if stage=='learn' and replay_path.exists():
                for f,q in zip(fit,m.load(root,'replay-'+name),strict=True):
                    m.fee(q['cost'])
                    check(q['actions']==0 and q['sha']==f['sha'],'zero new acquisitions')
                    for cap,tag in [('16','live'),('32','live-cold')]:
                        v=f['logs'][cap]['live']
                        digest=m.sha({k:r for k,r in v.items() if k!='prior'})
                        check(q['log'][cap]==dict(trajectory=digest,sha=f['arms'][tag]['sha']),'replay')
                        measures['replay_checks']+=1
            if name=='pulse':
                for j in range(3,40,5):
                    check(paid[j]['sha']==paid[j+1]['sha'],'pulse blind')
                    for key in fit[j]['arms']:
                        check(fit[j]['arms'][key]['raw']==fit[j+1]['arms'][key]['raw'],'twin parity')
                        for cap,score in grade[j]['arms'][key].items():
                            other=grade[j+1]['arms'][key][cap]
                            gap=limits['pulse_conflicts'][j//5]
                            check(score['prediction']==other['prediction'] and
                                  score['hits']+other['hits']<=4096-gap,'paired upper bound')
            results.setdefault(stage,{})[name]=aggregate(data,limits)
        stats[stage]=dict(measures)
    return dict(bounds=limits,counts=stats,columns=['hits','service','layout','signed_permutation'],
                outcomes=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--stages',nargs='+',default=['fit','rival'])
    p.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=p.parse_args()
    print(m.canonical(run(args.root,args.stages,args.buyers)).decode())
