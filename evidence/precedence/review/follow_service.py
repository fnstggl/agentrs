"""Read repeated decisions, cumulative charges and warm-state transitions."""
from collections import Counter,defaultdict
import numpy as np
if __package__:
    from .follow_core import m,check,Judge,predict
    from .follow_choices import choice,check_layout,menu,weights,lag,retain
    from .follow_read import arguments
    from . import precedence_read as r
else:
    from follow_core import m,check,Judge,predict
    from follow_choices import choice,check_layout,menu,weights,lag,retain
    from follow_read import arguments
    from precedence.review import precedence_read as r

LEARN=('retain','erase','final','single')
ROUTINES=LEARN+('cache','incremental','quick','fresh','population','early')


def counters(x,y):
    return dict(errors=[int(np.count_nonzero(predict([k,[]],x)!=y)) for k in (0,1)],n=len(x))


def base(z,x,y,state,method,stats):
    n=len(x)
    log=z['work']
    raw=counters(x,y)
    mem=raw if method in ('cache','incremental') else {}
    if 'layout' in state:
        prev=state['layout']
        full=int((predict(prev,x)!=y).sum())
        check(full==state['paid']+int((predict(prev,x[state['n']:])!=y[state['n']:]).sum()),
              'cache increment')
        if min(full,24*n-full)*100<=19*24*n:
            check(log==dict(reuse=True,paid=full) and z['spec']==prev,'reuse')
            stats.update(cache_reuse=1)
            return dict(raw,layout=prev,paid=full)
        stats.update(cache_reject=1)
    lags=lag(x,y)
    check(lags==log['errors'],'lag costs')
    if min(lags)*100<=19*24*n:
        check(z['spec']==[int(np.argmin(lags)),[]] and len(log)==1,'recognized')
        return mem
    start=m.rng(844222+n).random((2,6,30)).argsort(2)
    if method=='incremental' and 'saved' in state:
        start[:,0]=[state['saved'][k][0] for k in ('2','3')]
        stats.update(warm_starts=2)
    check(np.array_equal(start,log['starts']) and log['evaluations']==24576,'initial bindings')
    pool=np.array(log['terminal'])
    check(pool.shape==(12,33) and np.all(np.sort(pool[:,1:31])==np.arange(30))
          and np.all((pool[:,32]>=0)&(pool[:,32]<2048)),'outputs')
    for k in (0,1):
        rows=pool[6*k:6*k+6]
        check(np.all(rows[:,0]==k+2),'policy')
        merged=np.concatenate((start[k],rows[:,1:31]))
        d=(m.orders(k+2,merged,np.array(x))!=y).sum((1,2))
        e=np.minimum(d,24*n-d)
        check(np.array_equal(e[6:],rows[:,31]) and np.all(e[:6]>=e[6:]),'rescore')
    first=int(pool[:,31].argmin())
    winner=[int(pool[first,0]),pool[first,1:31].tolist()]
    check(first==log['rank'] and z['spec']==winner,'script winner')
    if method=='incremental':
        mem.update(saved=retain(log,1))
    if method=='cache':
        mem.update(layout=winner,paid=int((predict(winner,x)!=y).sum()))
    stats.update(base_restarts=12)
    return mem


def population(z,x,y,state,ref,stats):
    n=len(x)
    if n>=16:
        fresh=ref['arms']['rival' if n==16 else 'rival-cold']
        check(z['raw']==fresh['raw'] and z['spec']==fresh['spec'],'population match')
    errors=lag(x,y)
    log=z['work']
    if min(errors)*100<18*len(x)*24:
        check(log==dict(errors=errors) and z['spec']==[int(np.argmin(errors)),[]],'fast exit')
        return state
    if n<16:
        return base(z,x,y,{},'quick',stats)
    history=state.get('next',8)
    subset=[s for s in fresh['work']['stages'] if s['n']>=history]
    check(subset==log['stages'] and log['selected']==fresh['work']['survivors'][0],
          'continuation vs cold')
    live=len(state.get('bank',[]))
    for v in subset:
        h=v['n']
        live=r.stage_bill(v,x[:h],y[:h],160000 if n==h else 50000,h<n,live)
    retained=z['state']['bank']
    last=subset[-2]
    check(last['bank']==m.sha(retained) and last['size']==len(retained) and last['n']==n-4,
          'persisted population')
    q=np.array(retained)
    check(q.shape==(len(retained),32) and np.all(np.sort(q[:,1:31])==np.arange(30)) and
          np.all(np.isin(q[:,0],[2,3])),'population syntax')
    sign=int(np.count_nonzero(y[:2])>24)
    for k in (2,3):
        rows=q[q[:,0]==k]
        if not len(rows):
            continue
        d=m.orders(k,rows[:,1:31],np.array(x[:-4]))^sign
        check(np.array_equal((d!=y[:-4]).sum((1,2)),rows[:,31]),'retained price')
    stats.update(population_repriced=len(q))
    r.rival(fresh,x,y,stats)
    return dict(next=n,bank=retained)


def decide(z,x,y,state,method,prior,ref,stats):
    if method=='early':
        check(z['spec']==[0,[]],'early default')
        return {}
    if method in LEARN:
        if not state:
            choice(z,x,y,prior,stats)
        elif 'terminal' not in z['work']:
            losses=lag(x,y)
            check(100*min(losses)<=19*24*len(x) and z['work']==dict(errors=losses)
                  and z['spec']==[int(np.argmin(losses)),[]],'lag erasure')
        else:
            check_layout(z,x,y,prior,stats,state,True)
            check(z['spec']==menu(z['layout'],z['menu'],x,y,prior,stats),'warm gate')
        return retain(z['work'],3) if method in ('retain','final') else {}
    if method=='fresh':
        r.terminal(z,x,y,'anneal',stats)
        return {}
    if method=='population':
        return population(z,x,y,state,ref,stats)
    return base(z,x,y,state,method,stats)


def service(t,a,grades,ref,prior,stats):
    g,k=t['g'],t['k']
    spec,h,_=r.validate(t,stats)
    check(t['sha']==a['sha']==grades['sha']==ref['sha'],'active order')
    check(set(a['methods'])==set(grades['arms'])==set(ROUTINES),'service arms')
    check(m.eligible(a['load']) and m.eligible(a['select']) and
          a['load']['cpu']>=a['select']['cpu'],'all prior loading')
    judge=Judge(g,spec,h,stats)
    outcomes={}
    for method in ROUTINES:
        state={}
        calls=a['methods'][method]
        rows=grades['arms'][method]
        caps=(32,) if method in ('single','final') else (0,1,2) if method=='early' else (4,8,16,32)
        check(set(rows)==set(calls)==set(map(str,caps)),'service calls')
        builds=[a['load']] if method in LEARN else []
        fees=[]
        for n in caps:
            x,y=t['x'][:n],t['y'][:n]
            z,v=calls[str(n)],rows[str(n)]
            check(z['pre']==m.sha(state) and m.sha([x,y])==z['prefix'],'request')
            state=decide(z,x,y,state,method,prior,ref,stats)
            check(state==z['state'] and z['post']==m.sha(state)
                  and len(m.canonical(state))==z['storage'],'retained bytes')
            builds.append(z['build'])
            fees.append(v['fee'])
            release=m.combine(*builds)
            check(release==z['cost'] and 26*n==v['moves'],'fee')
            cumulative=m.combine(release,*fees)
            check(cumulative==v['cumulative'],'cumulative')
            score=judge.grade(z,x,y,v,t['ok'],cumulative)
            outcomes[method,n]=(score,cumulative['cpu'],z['storage'],v['ok'])
            stats.update(calls=1,build_cpu=z['build']['cpu'])
    for key in ('final','single'):
        check(a['methods'][key]['32']['raw']==a['methods']['erase']['32']['raw'],'cold')
    return outcomes


def run(root,checkpoint):
    stats=Counter()
    all_rows=defaultdict(list)
    for t,a,g,rival in zip(*(m.read(root,k) for k in
                       ('buy-active','service','grade-service','rivals-active')),strict=True):
        try:
            prior=weights(root,t['g']-m.START,checkpoint)
            all_rows[t['k']].append(service(t,a,g,rival,prior,stats))
        except Exception as err:
            raise ValueError((t['g'],t['k'])) from err
    out={}
    for law,data in all_rows.items():
        check(len(data)==8,'paired')
        vals={}
        for key in sorted(data[0]):
            a,n=key
            z=np.array([q[key] for q in data])
            vals[f'{a}/{n}']=[int(z[:,0].sum()),int((20*z[:,0]>=19*9216).sum()),
                              float(z[:,1].sum()),int(z[:,2].max()),int(8-z[:,3].sum())]
        out[law]=vals
    return dict(stats=stats,checkpoints=bool(checkpoint),laws=out,
                fields='hits met cumulative_cpu max_bytes misses'.split())


if __name__=='__main__':
    args=arguments().parse_args()
    print(m.canonical(run(args.root,None if args.logs_only else args.cache)).decode())
