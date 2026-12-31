"""Read the selected structures. Check MAP and projected risk across the full prior."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import joint_policy as p
else:
    import joint_policy as p
h,s=p.h,p.s
require=s.require


def binary_loss(z,y,goals,w):
    # This second implementation preserves operation order to verify the
    # recorded byte hashes. Decisions are also checked by the moment identity.
    counts=z.sum(0)
    y=np.asarray(y,float)
    a=y@z
    c=np.stack((len(y)-counts-y.sum()+a,y.sum()-a,counts-a,a),1)
    f,t=p.PRICES.T
    dens=np.exp(c@np.log(np.array([1-f,f,1-t,t])))
    head=(dens@p.PRICES)/dens.sum(axis=1)[:,None]
    return ((head[:,0]+goals*(head[:,1]-head[:,0])-p.forecast(goals,w)[:,None])**2).mean(axis=0)


def moments(goals,freq,mass,bins):
    # E[(a+d*I-m)^2] = E[m^2] + a^2 - 2a E[m]
    #                  + (b^2-a^2) E[I] - 2(b-a) E[I*m].
    m=p.mean(goals,mass,bins)
    a,b=bins.T
    return np.dot(m,m)/len(m)+a*a-2*a*m.mean()+(b*b-a*a)*freq-2*(b-a)*(goals.T@m)/len(m)


def distribution(z,y,mass):
    counts=s.sufficient(z[:,0].astype(int).tolist(),y)
    split=[]
    for sign in (False,True):
        value=0
        for a,b in s.HEADS:
            if (a>10)==sign:
                value+=(20-a)**counts[0]*a**counts[1]*(20-b)**counts[2]*b**counts[3]
        split.append(value)
    return [mass[0]*d/sum(split) for d in split]+p.laws(mass)[1:]


def competitor(row,x,y,mode):
    info=row['info']
    require(info['candidates']==2**21 and info['observations']==len(x) and
            info['goals']==98304 and info['observation_tests']==len(x)*1058 and
            info['assignments']==1058*18 and info['truth_pairs']==98304*1058 and
            info['paid_assignments']==32*len(x) and info['head_slots']==(len(x)+1)**2,
            'external work')
    require(max(abs(v-u) for v,u in zip(mode,info['posterior'],strict=True))<1e-12
            and -1e-10<=info['real_loss']<=info['best']['loss']+1e-10
            and info['best']['loss']<=info['prior']['loss']+1e-10,'external objective')
    for label in ('best','prior'):
        point=info[label]
        number=point['id']
        require(0<=number<(1<<21),'external index')
        f=bool(number>>20)
        masks=[(number>>(4*j))&15 for j in range(5)]
        if label=='best':
            require(f is row['shift'] and masks==row['masks'],'export identity')
        else:
            require((f,tuple(masks)) in p.CATALOG,'in-prior')
        z=s.feasible(x,f,masks)
        require(sum(bit<<i for i,bit in enumerate(z))==point['clean'],'external clean trace')
        require(max(abs(float(v)-u) for v,u in zip(s.head(z,y),point['head'],strict=True))<1e-12,
                'external calibration')
    return info['best']['id']!=info['prior']['id']


def audit(folder,buyer):
    rows=h.read(folder,'fit',buyer)
    tapes=h.read(folder,'tapes',buyer)
    grid=p.setup()
    goals=grid[2]
    freq=goals.mean(axis=0)
    setup=json.loads((folder/f'fit-{buyer}-setup.json').read_bytes())
    require(all(r['detail']['grid']==grid[-1] for r in setup) and setup,'setup')
    log=[]
    diff=Counter()
    errors=Counter()
    ties=Counter()
    for k,row in rows.items():
        tape=tapes[k]
        xx,yy=h.check_tape(tape)
        site=s.site(*k)
        arms=row['arms']
        require(row['sha']==tape['sha'] and
                set(arms)=={'oracle','start','map','project','challenge'},'fit identity')
        for cap in ('16','32'):
            n=int(cap)
            x,y=xx[:n],yy[:n]
            a={method:arm[cap] for method,arm in arms.items()}
            for method in a.values():
                require(method['prefix']==s.sha([x,y]) and method['within'] is h.eligible(method['cost']),
                        'price and cap')
            require(a['start']['info']=={'fixed':True} and a['start']['shift'] is False
                    and a['start']['masks']==[15]*5,'original')
            require(a['oracle']['info']=={'privileged':True}
                    and a['oracle']['shift'] is bool(site.shift)
                    and tuple(a['oracle']['masks'])==site.masks,'oracle')
            z=p.designs(x)
            mass,bins,_=p.exact(z,y)
            mode=distribution(z,y,mass)
            if competitor(a['challenge'],x,y,mode):
                diff['challenge_vs_prior']+=1
            objective=moments(goals,freq,mass,bins)
            w=p.replay(z,y)
            losses=binary_loss(z,y,goals,w)
            choices=[]
            for name,first,second in (('map',-mass,-w.sum(1)),('project',objective,losses)):
                saved=a[name]
                rec=saved['info']
                j=rec['chosen']
                require(rec['models']==1058 and rec['probabilities']==s.sha(w.tobytes())
                        and rec['ranks']==s.sha(second.tobytes()),'rank bytes')
                ranks=np.round(second,13)
                require(j==int(ranks.argmin()) and second[j]==rec['objective'] and
                        p.CATALOG[j]==(saved['shift'],tuple(saved['masks'])),'selection')
                if j!=int(np.round(first,13).argmin()):
                    require(first[j]-first.min()<2e-13,'independent ranking')
                    ties[name+'_boundary']+=1
                if np.count_nonzero(ranks==ranks[j])>1:
                    ties[name]+=1
                errors[name]=max(errors[name],float(abs(first-second).max()))
                choices.append(j)
            diff['map_vs_project']+=int(choices[0]!=choices[1])
            log.append([*k,cap,*choices,a['challenge']['info']['best']['id']])
    require(max(errors.values())<1e-12,'all entries')
    return dict(log=s.sha(log),prefixes=len(log),per_method=1058*len(log),max_error=errors,
                differing=diff,rounded_ties=ties,setup=h.timing(r['cost'] for r in setup),
                setup_count=len(setup))


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    print(s.canonical({b:audit(folder,b) for b in sys.argv[2:] or s.BUYERS}).decode())
