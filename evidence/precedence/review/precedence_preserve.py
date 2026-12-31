"""Paired endpoint checks for the retained relation criterion."""
import numpy as np
if __package__:
    from . import precedence_math as m, precedence_guidance as gu
else:
    import precedence_math as m, precedence_guidance as gu
p=gu.p
check=m.check
ACTIONS={'anchor':('true',.35,'retain'), 'paid':('true',0.,'paid'),
         'no-info':('disabled',.35,'retain'), 'release':('true',.35,'paid'),
         'rank':('true',0.,'retain'), 'initial':('true',.35,'first'),
         'displaced':('shift',.35,'retain'), 'repeat-anchor':('true',.35,'retain')}
EDIT=('anchor-cut','anchor-sham','anchor-restore')
FULL=('anchor-cold','paid-cold','no-info-cold')


def search(w,x,y,theta,disabled,scale,stats):
    check((w['search_weight'],w['attempts'],w['tested'])==(scale,12288,24588),'size')
    check(w['initial_model']==theta[1],'weights')
    f,_=p.features(x[None],y[None],gu.KEYS)
    probs=np.full((900,4),.25) if disabled else p.predict(f,theta[0])
    check(p.signature(probs)==w['logits'] and p.signature(f)==w['features'],'forecasts')
    q=np.asarray(w['initial'])
    z=np.asarray(w['terminal'])
    check(q.shape==(2,6,30) and z.shape==(12,33) and q.dtype.kind==z.dtype.kind=='i' and
          np.all(np.sort(q)==np.arange(30)) and np.all(np.sort(z[:,1:31])==np.arange(30)),
          'permutations')
    metrics=[]
    estimates=[]
    for i,mode in enumerate((2,3)):
        rows=z[6*i:6*(i+1)]
        check(np.all(rows[:,0]==mode) and np.all((0<=rows[:,-1])&(rows[:,-1]<2048)),'trial')
        proposals=np.concatenate([gu.starting(mode,len(x),6),q[i],rows[:,1:31]])
        random,offers,final=gu.objective(probs,proposals,mode).reshape(3,6)
        direct=(m.orders(mode,proposals[6:],x)!=y).sum((1,2))
        initial,terminal=np.minimum(direct,x.size-direct).reshape(2,6)
        estimates.append(np.stack([random,offers],axis=1))
        metrics.append(np.stack([initial,offers,final],axis=1))
        check(np.array_equal(terminal,rows[:,31]) and np.all(random<=offers+1e-8) and
              np.all(terminal-scale*final<=initial-scale*offers+1e-8),'winner bound')
    delta=max(float(np.abs(np.concatenate(metrics)-w['scores2']).max()),
              float(np.abs(np.asarray(estimates)-w['scores']).max()))
    stats['max_offer_diff']=max(stats['max_offer_diff'],delta)
    check(delta<1e-6,'objective')
    stats.update(checked_paths=1,offers=12)
    return np.concatenate(metrics)


def choices(root,cache,t,arms,stats):
    check(set(arms)==set(ACTIONS)|set(EDIT)|set(FULL),'roster')
    par=gu.parameters(root,cache,t['g']-m.START)
    for n in (16,32):
        x=np.asarray(t['x'][:n])
        y=np.asarray(t['y'][:n])
        prefix=m.sha([t['x'][:n],t['y'][:n]])
        direct=np.array([int((m.simulate([j,[]],x)!=y).sum()) for j in (0,1)])
        error=np.minimum(direct,x.size-direct)
        reference={}
        for name in (tuple(ACTIONS) if n==16 else FULL):
            choice=arms[name]
            w=choice['work']
            kind,scale,rank=ACTIONS[name.removesuffix('-cold')]
            check(prefix==w['prefix']==choice['prefix'] and not choice['direct'],'prefix')
            if int(error.min())*100<=19*x.size:
                expected=[int(error.argmin()),[]]
                check(w==dict(control=expected,errors=error.tolist(),prefix=prefix),'lag')
            else:
                k=(kind,scale)
                if k not in reference:
                    params=par['true' if kind=='disabled' else kind,10000]
                    metrics=search(w,x,y,params,kind=='disabled',scale,stats)
                    reference[k]=w,metrics
                prior,metrics=reference[k]
                fixed=set(prior)-{'terminal','rule','rank','loss','selection'}
                check(set(prior)==set(w) and all(w[j]==prior[j] for j in fixed),'shared bank')
                rows=prior['terminal']
                if rank=='first':
                    rows=[[2+i//6,*w['initial'][i//6][i%6],int(metrics[i,0]),0] for i in range(12)]
                check(w['rule']==rank and w['terminal']==rows,'choice set')
                costs=np.array(rows)[:,31]
                c=.35 if rank=='retain' else 0.
                evaluate=costs-c*metrics[:,2]
                actual=costs-c*np.array(w['scores2'])[:,2]
                check(np.array_equal(actual,w['selection']) and np.max(np.abs(evaluate-actual))<1.e-6,
                      'selection')
                winner=int(actual.argmin())
                check(evaluate[winner]<=evaluate.min()+1e-6 and winner==w['rank'] and
                      costs[winner]==w['loss'],'tie selection')
                stats.update(nominations=1,near_ties=int(np.sum(evaluate<evaluate.min()+1.e-8)>1))
                expected=[rows[winner][0],rows[winner][1:31]]
            check(choice['spec']==expected,'release')
        key='-cold' if n==32 else ''
        anchor=arms['anchor'+key]['work']
        paid=arms['paid'+key]['work']
        check(anchor.get('initial')==paid.get('initial'),'matched starts')
    live=arms['anchor']
    mode,layout=live['spec']
    for name in (*EDIT,'repeat-anchor'):
        z=arms[name]
        cut=name=='anchor-cut' and mode>=2
        model=[mode+2 if cut else mode,[gu.RELABEL[j] for j in layout] if name=='anchor-sham' else layout]
        check(z['spec']==model and z['direct']==cut and z['work']==live['work'],'intervention')
        check(all(z[field]==live[field] for field in ('charge','nodes','cells')),'bill')
        if mode<2 or name in ('anchor-restore','repeat-anchor'):
            check(z['raw']==live['raw'],'reinstatement')


def effects(g,stats):
    names=dict(live='anchor',cut='anchor-cut',restore='anchor-restore',
               sham='anchor-sham',identity='repeat-anchor')
    gu.effects(dict(arms={k:g['arms'][v] for k,v in names.items()}),stats)
