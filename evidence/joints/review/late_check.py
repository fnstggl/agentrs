"""Independent replay of the held checkpoint branches and their applications."""
import json
import sys
from collections import Counter
from itertools import permutations
from math import sqrt,log,fsum
from pathlib import Path
import numpy as np
from joints.review import joint_selection as competitor
if __package__:
    from . import late_exposure as port
else:
    import late_exposure as port
a,s,h,require=port.a,port.s,port.h,port.require
ARMS=('early','frozen','revise','suppress','rebuild','pooled','challenge',
      'repeat','neutral','old','mutate','restore')
RELOAD={'revise','suppress','repeat','neutral','old','mutate','restore'}


def prepare(branches,name):
    x,y=branches.get(name,branches['actual'])
    fit_n=16 if name in ('early','frozen') else (24 if name=='suppress' else 32)
    app_n=16 if name=='early' else 32
    return x[:fit_n],y[:fit_n],x[:app_n],y[:app_n]


def selection(item,fit,name,u,v,prior,traces):
    z,w,states,delta=traces
    info=item['info']
    if name=='challenge':
        orig=a.m.pol.designs(u)
        probs,_,_=a.m.pol.exact(orig,v)
        competitor.competitor(item,u,v,competitor.distribution(orig,v,probs))
        return None,0.
    if name in RELOAD:
        require(item['steps']==states[16:] and states[:16]==fit['common'],'branch state')
    if name in ('early','frozen'):
        require(states==fit['common'] and states[-1]['h']==fit['checkpoint']
            and w.nbytes==fit['bytes'],'initial checkpoint')
    pooled=name=='pooled'
    if pooled:
        cold=a.ordered_state(prior,z,v)
        delta=max(delta,float(abs(cold-w).max()))
        w=cold
    require(s.sha(w.tobytes())==info['states'],'state commitment')
    expected,risk=a.choose(prior,z,v,pooled)
    for key in ('index','count','pair'):
        require(info[key]==expected[key],'selected candidate')
    delta=max(delta,abs(info['risk']-expected['risk']),
          max(abs(x-y) for x,y in zip(info['winning_head'],expected['winning_head'],strict=True)))
    if name in ('pooled','rebuild'):
        rounded=a.risk_bytes(z,v,w,pooled)
        require(info['risks']==s.sha(rounded.tobytes()) and info['membership']==expected['membership']
                and info['bank']==2147 and info['goals']==2048,'risk array')
        delta=max(delta,float(abs(risk-rounded).max()),abs(info['p_selected']-expected['p_selected']),
                  float(abs(np.asarray(info['masses'])-expected['masses']).max()))
        require(info['rank_masses']==info['masses'],'rank mass')
        require(len(info['forecasts'])==(0 if pooled else 32),'forecast count')
        initial=np.repeat((prior/18)[:,None],18,axis=1)
        for j,event in enumerate(info['forecasts']):
            pre=initial if j==0 else a.exact_state(prior,z[:j],v[:j])
            p=(pre*a.PRICES.T[z[j].astype(int)]).sum()
            delta=max(delta,abs(float(p)-event['p']))
            before=s.sha(initial.tobytes()) if j==0 else states[j-1]['h']
            expected_pair=a.membership(pre.sum(1),False)[1]
            msg={k:t for k,t in event.items() if k!='before'}
            require(event['n']==j and event['state']==before and event['pair']==expected_pair
                    and event['before']==s.sha([u[:j+1],v[:j],msg]),'chronology')
    require(delta<1.e-12,'fit arithmetic')
    return expected['index'],delta


def transition(site,program,x):
    # Distinguish a wrong assignment update from a terminal clean mismatch.
    target=s.table(site.shift,site.masks)
    retained=s.table(program['shift'],program['masks'])
    for i,w in enumerate(x):
        left=right=s.UNIVERSE
        for j,t in enumerate(w):
            left&=target[t]
            right&=retained[t]
            if left!=right:
                return [i+1,j+1]
    return None


def inspect(tape,goal,fit,grade,prior):
    g,k=tape['g'],tape['k']
    x,y=tape['x'],tape['y']
    paths=a.forks(x,y,tape['nx'],tape['ny'])
    site=s.site(g,k)
    traces={}
    arms,apps=fit['arms'],grade['arms']
    require(set(arms)==set(apps)==set(ARMS) and arms['early']==arms['frozen'],'branch coverage')
    require(tape['sha']==fit['sha']==grade['sha'] and grade['goals']==goal['digest'],'late linkage')
    outcomes={}
    maxerr=Counter()
    usage=Counter()
    for name in ARMS:
        item=arms[name]
        current,observed,words,labels=prepare(paths,name)
        key=s.sha([current,observed])
        require(item['prefix']==key,'solver evidence')
        if key not in traces:
            traces[key]=a.walk(current,observed,prior)
        idx,err=selection(item,fit,name,current,observed,prior,traces[key])
        z,c=a.graph(item,words+goal['x'],idx)
        usage|=Counter(c)
        ok=h.eligible(item['cost'])
        if name in RELOAD:
            boot=arms['early']['cost']
            ok=ok and h.eligible(boot) and item['cost']['cpu']+boot['cpu']<=10
        require(item['within'] is ok,'runtime')
        rec=apps[name]
        valid=ok and h.eligible(rec['cost'])
        require(rec['prefix']==s.sha([words,labels]) and rec['within'] is valid,'head input')
        price,loss,q,long,_=a.quality(rec,z,labels,goal['truth'],item['hash'],valid)
        maxerr|=Counter(selection=err,head=price,objective=loss)
        outcomes[name]=dict(q=q,long=long,valid=valid,original=item['hash']==arms['early']['hash'],
            exact=(item['shift']==bool(site.shift) and item['masks']==list(site.masks)),
            held=goal['x'] and (rec['z']==site.clean(goal['x'])))
    for other in ('restore','rebuild'):
        b=arms[other]
        require(b['raw']==arms['revise']['raw'] and b['info']['states']==arms['revise']['info']['states'],
                'restored choice')
        require(all(apps[other][key]==apps['revise'][key] for key in
                ('head','hash','z','q','long','fit_z','prefix')),'restored application')
    require(arms['restore']['steps']==arms['revise']['steps'] and
            arms['mutate']['steps'][:8]==arms['revise']['steps'][:8]==arms['suppress']['steps'] and
            arms['mutate']['steps'][8:]!=arms['revise']['steps'][8:],'suffix intervention')
    failure=port.first(site.clean(x),apps['frozen']['fit_z'])
    record=dict(g=g,k=k,first_assignment=transition(site,arms['early'],x),first_bit=failure,
          changed_on_flip=arms['mutate']['hash']!=arms['revise']['hash'],
          first_flip=port.first(arms['revise']['steps'],arms['mutate']['steps'])+16,
          cut24=arms['suppress']['hash']!=arms['revise']['hash'])
    return outcomes,maxerr,usage,record


def aggregate(rows):
    contrasts=[]
    cells={}
    radius=sqrt(log(40*len(s.LAWS)*len(ARMS)*(len(ARMS)-1))/4)
    for k in s.LAWS:
        values=[rows[g,k] for g in s.GROUPS]
        details={}
        for name in ARMS:
            cases=[item[name] for item in values]
            q=[z['q'] for z in cases]
            details[name]=dict(mean=fsum(q)/8,long=fsum(z['long'] for z in cases)/8,
                invalid=sum(not z['valid'] for z in cases),target=sum(t>=.97 for t in q),
                exact=sum(z['exact'] for z in cases),held=sum(z['held'] for z in cases),
                changed=sum(not z['original'] for z in cases))
        for m,n in permutations(ARMS,2):
            diffs=[v[m]['q']-v[n]['q'] for v in values]
            score=fsum(diffs)/8
            contrasts.append([k,m,n,score,sum(q>0 for q in diffs),sum(q==0 for q in diffs),
                     max(-1.,score-radius),min(1.,score+radius)])
        cells[k]=details
    return dict(cells=cells,contrast_digest=s.sha(contrasts),ordered=len(contrasts),radius=radius,
                unrestricted=sum(r[-2:]==[-1.,1.] for r in contrasts),
                reopen=[r[:6] for r in contrasts if r[0] in s.LAWS[3:] and r[1]=='revise'])


def check(folder):
    result=port.review(folder)
    tapes,goals,fits,grade=[h.read(folder,'late-'+key) for key in ('tapes','goals','fits','grades')]
    history=json.loads((folder/'learning.json').read_bytes())
    metrics=Counter()
    limits=Counter()
    measurements={}
    diagnostics=[]
    for key,t in tapes.items():
        p=history[t['g']-s.GROUPS.start]
        require(p['h']==t['g']-s.GROUPS.start,'practice pairing')
        target,errors,usage,record=inspect(t,goals[key],fits[key],grade[key],a.profile(p))
        metrics|=errors
        limits|=usage
        measurements[key]=target
        diagnostics.append(record)
    for g in s.GROUPS:
        f,b=(fits[g,k] for k in ('Mesh','Stop'))
        require(f['common']==b['common'],'twinned checkpoint')
        for mode in ('early','frozen','suppress','repeat','neutral','old'):
            require(f['arms'][mode]['raw']==b['arms'][mode]['raw']
                    and f['arms'][mode]['info']['states']==b['arms'][mode]['info']['states'],
                    'twinned state')
    setup=json.loads((folder/'late-fits-setup.json').read_bytes())
    require(setup and all(rec['detail']['learned']['proposals']==s.sha(a.lineage.WORLD)
                          for rec in setup),'program catalog')
    times={name:h.timing(r['arms'][name]['cost'] for r in fits.values())
           for name in ARMS if name!='frozen'}
    total_fits=fsum(q['cpu'] for q in times.values())
    judge=h.timing(item['cost'] for r in grade.values() for item in r['arms'].values())
    return dict(orders=s.sha(result),applications=len(tapes)*len(ARMS),programs=len(tapes)*(len(ARMS)-1),
            held=len(tapes)*len(ARMS)*256,hashes=[s.sha(list(z.values())) for z in (fits,grade)],
            max_error=metrics,peak=limits,setup=h.timing(z['cost'] for z in setup),
            application=judge,selection=times,selection_cpu=total_fits,diagnostics=diagnostics,
            **aggregate(measurements))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    print(s.canonical(check(folder)).decode())
