"""Reprice learned binding offers from public transcripts and locally regenerated weights."""
from functools import lru_cache
import gzip
import json
import numpy as np
if __package__:
    from . import precedence_math as m, precedence_practice as p
else:
    import precedence_math as m, precedence_practice as p

check=m.check
LEARN=dict(live=('true',10000),hundred=('true',100),thousand=('true',1000),
           start=('true',0),disabled=('true',0),blind=('blind',10000),
           repeat=('repeat',10000),shift=('shift',10000))
EDITS=('identity','restore','sham','cut')
COLD={k+suffix for k in ('live','disabled') for suffix in ('-cold','-long-cold')}
KEYS=np.stack(np.indices((30,30)),axis=-1).reshape(1,-1,2)
RELABEL=[m.INDEX[(a+1)%6,(b+1)%6] for a,b in m.ARCS]


@lru_cache(maxsize=8)
def parameters(root,cache,g):
    logs=json.loads(gzip.decompress((root/'practice.json.gz').read_bytes()))[g]
    check(logs['g']==g,'history')
    bank={}
    for n in (0,100,1000,10000):
        if n:
            data=json.loads((cache/str(g)/f'{n}.json').read_bytes())
            check((data['g'],data['n'])==(g,n),'release identity')
        for kind in p.MODES:
            theta=[np.asarray(v,dtype=float) for v in data['src'][kind][0]] if n else p.initial(g)
            sig=p.signature(*theta)
            check(sig==logs['snapshots'][str(n)][kind],'release signature')
            bank[kind,n]=theta,sig
    return bank


@lru_cache(maxsize=8)
def starting(mode,n,starts):
    # Each offer uses 29 shuffle draws, then two endpoints and a test per step.
    r=np.random.RandomState(69735+n+81*(mode-2))
    draws=r.randint(0,2**32,size=(starts,29+3*1024),dtype=np.uint32)
    layouts=[]
    for row in draws:
        deck=list(range(30))
        for j,coin in zip(range(29,0,-1),row):
            k=int(coin)%(j+1)
            deck[j],deck[k]=deck[k],deck[j]
        layouts.append(deck)
    return np.array(layouts)


def objective(prob,layouts,mode):
    # All unordered pairs, averaged over the two directions.
    u,v=np.asarray(m.ARCS)[layouts].transpose(2,0,1)
    i,j=np.tril_indices(30,-1)
    x=u[:,i]==v[:,j]
    y=v[:,i]==u[:,j]
    code=np.where(x&y,mode,(x|y).astype(int))
    L=np.log(prob.reshape(30,30,4))
    return ((L[i,j,code]-L[i,j,0])+(L[j,i,code]-L[j,i,0])).sum(1)/2


def check_model(work,n,key,par,x,y,f,stats):
    starts,steps=(8,6144) if key.endswith('-long-cold') else (6,2048)
    branch=key.split('-')[0]
    theta,sig=par[LEARN[branch]]
    check(sig==work['initial_model'],'initial model')
    check(p.signature(f)==work['features'],'feature receipt')
    prediction=p.predict(f,theta) if branch!='disabled' else np.full((900,4),.25)
    check(p.signature(prediction)==work['logits'],'posterior predictions')
    q=np.array(work['initial'])
    z=np.array(work['terminal'])
    check(q.shape==(2,starts,30) and z.shape==(2*starts,33) and q.dtype.kind==z.dtype.kind=='i'
          and np.all(np.sort(q)==np.arange(30)) and np.all(np.sort(z[:,1:31])==np.arange(30)),
          'binding permutations')
    check(work['attempts']==2*starts*1024 and work['evaluations']==2*starts*steps,'counts')
    for i,mode in enumerate((2,3)):
        first=starting(mode,n,starts)
        candidates=np.concatenate([first,q[i]])
        a=objective(prediction,candidates,mode).reshape(2,starts).T
        discrepancy=float(np.abs(a-work['scores'][i]).max())
        stats['max_offer_diff']=max(stats['max_offer_diff'],discrepancy)
        check(discrepancy<1e-6 and np.all(a[:,1]>=a[:,0]-1.e-8),'offer values')
        rows=z[i*starts:(i+1)*starts]
        check(np.all(rows[:,0]==mode) and np.all((rows[:,-1]>=0)&(rows[:,-1]<steps)),'restart')
        for idx,layout in enumerate((q[i],rows[:,1:31])):
            direct=np.count_nonzero(m.orders(mode,layout,x)!=y,axis=(1,2))
            errors=np.minimum(direct,x.size-direct)
            check(np.all(errors>=rows[:,31] if idx==0 else errors==rows[:,31]),'full-script rate')
    j=int(z[:,31].argmin())
    check(work['rank']==j and work['loss']==z[j,31],'chosen cost')
    stats.update(model_predictions=1,offers=2*starts,forecast_pairs=900)
    return [int(z[j,0]),z[j,1:31].tolist()]


def choices(root,cache,t,arms,stats):
    check(set(arms)==set(LEARN)|set(EDITS)|COLD,'learner roster')
    par=parameters(root,cache,t['g']-m.START)
    check(len(arms)==16,'arms')
    for n in (16,32):
        x=np.array(t['x'][:n])
        y=np.array(t['y'][:n])
        loss=[int((m.simulate([u,[]],x)!=y).sum()) for u in (0,1)]
        costs=[min(a,x.size-a) for a in loss]
        control=min(costs)*100<=19*x.size
        if not control:
            f,b=p.features(x[None],y[None],KEYS)
        for key in (LEARN if n==16 else sorted(COLD)):
            arm=arms[key]
            if control:
                check(arm['work']==dict(errors=costs),'automatic lag')
                model=[int(np.argmin(costs)),[]]
            else:
                obs=b if key=='blind' else f
                model=check_model(arm['work'],n,key,par,x,y,obs,stats)
            check(arm['spec']==model and not arm['direct'],'learned release')
    live=arms['live']
    mode,pair=live['spec']
    for name in EDITS:
        z=arms[name]
        changed=mode>=2 and name=='cut'
        spec=[mode+2 if changed else mode,
              [RELABEL[i] for i in pair] if name=='sham' else pair]
        check(z['spec']==spec and z['direct']==changed and z['work']==live['work'],'surgery')
        check(all(z[k]==live[k] for k in ('nodes','cells','charge')),'topology bill')
        if mode<2 or name in ('restore','identity'):
            check(z['raw']==live['raw'],'restoration')
        if name!='identity':
            check(all(z['cost'][k]>=live['cost'][k] for k in ('cpu','wall','kib')),'edit cost')


def effects(g,stats):
    base=g['arms']['live']
    for n in ('16','32'):
        a=base[n]
        for name in ('identity','restore','sham'):
            z=g['arms'][name][n]
            check(all(z[k]==a[k] for k in ('mask','head','hits','feature','prediction','floor')),
                  'equivalent treatment')
        z=g['arms']['cut'][n]
        stats.update({f'changed_{n}':int(a['feature']!=z['feature']),
                      f'flips_{n}':int(a['head']!=z['head']),
                      f'cut_loss_{n}':a['hits']-z['hits']})
