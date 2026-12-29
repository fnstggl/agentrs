"""C14. See causal_plan.md and g1_run.md. Development only."""
import json
import sys
from dataclasses import asdict, replace
import numpy as np
from .causal import fork, cut
from .panel import fast, weights
from .repair import train
from .attain import Adaptive, upper, OptimalBlind
from .blind import schedule
from .baselines import suite, association, scripts
from .cost import Meter
from .deploy import Challenge, matched
from .oracle import support
from .run import episode
from .schema import Step, load, require
from .worlds.pairs import twins
from .worlds.nuisance import variants
from .worlds.exceptions import alternatives
from .worlds.coupled import actuators

BLIND=('exact','fixed','fitted','nearest','spread','correlation')
VAR=('copies','duplicate')
REF={'joint':.96,'solved':1.,'high':.5,'free':1.}
MODES=('live','replay','buyer','reader','restored','restart')


def prepare(folder,seed,m):
    rows=[]
    agents,_=train(weights(folder,seed),seed,m,archive_out=rows)
    bank=scripts([(association(rows[i][0]),[t[5]-t[4] for t in rows[i:i+6]])
                  for i in range(0,len(rows),6)])
    m.add('training',updates=1)
    refs=suite(bank,None,m,seed)
    return agents['expanded'],dict(exact=OptimalBlind(0.),adaptive=Adaptive(),
                                   **{k:refs[k] for k in BLIND[1:]})


def draw(base,offset):
    return int(np.random.default_rng([base,offset,715]).integers(2))


def worlds(base,key,novel=False):
    if key=='copies':
        extra=variants(base)[0].extra
        if novel:
            from .worlds.pairs import details
            from .worlds.bench import circuit
            w,groups,_=details(base)
            u,v=[p for j,p in enumerate(groups) if j!=w.goal]
            extra=tuple(circuit(lambda x:((x>>u[j%2])&(x>>v[j//2%2])^j//4)&1) for j in range(13))
        return tuple(replace(w,extra=extra) for w in twins(base))
    if key=='duplicate':
        return tuple(replace(w,rows=w.rows[:6]+w.rows[1::-1] if novel else w.rows[:-1]+(w.rows[0],)) for w in twins(base+100))
    if key=='joint':
        return actuators(base+400,2,False)
    if key=='solved':
        return alternatives(base+500)[3]
    if key in ('high','free'):
        fees=(5,520,20) if key=='high' else (0,0,0)
        return tuple(replace(w,fees=fees) for w in twins(base+(600 if key=='high' else 700),hidden=False))
    raise ValueError(key)


def brief(r,q):
    rows=[load(t,Step) for t in r['steps']]
    return [q,r['cost'],''.join(str(z.pre.legal.index(z.decision.command)) for z in rows)]


def source(seed,i,a,refs,m,origin=810000000):
    base=origin+seed*1000+i
    out=dict(base=base)
    def run(w,domain,cap,agent):
        return episode(Challenge(w,domain,cap),agent,m,scorer=fast)
    for key,offset in zip(VAR,(0,100)):
        pair=worlds(base,key,origin in (830000000,850000000))
        side=draw(base,offset)
        domain=support(pair)
        z=fork(pair,side,a,4,m)
        panel={n:run(pair[side],domain,4,p) for n,p in dict(live=a,**refs).items()}
        for (n,r),q in zip(panel.items(),matched(list(panel.values()))):
            b=brief(r,q)
            if n=='live':
                require(b==[z[n]['quality'],z[n]['fee'],z[n]['seq']])
            else:
                z[n]=dict(quality=q,fee=b[1],seq=b[2])
        out[key]=z
    direct=twins(base+200,hidden=False)
    for k,agent in [('cut',a),('planner_cut',Adaptive())]:
        out[k]=cut(direct,draw(base,200),agent,4,m)
    w=twins(base+300,hidden=False)[draw(base,300)]
    first=[]
    sets=[]
    for g in (w.goal,(w.goal+1)%3):
        env=replace(w,goal=g)
        b=Challenge(env,range(64),2)
        opts=np.flatnonzero(association(b.reset())==1).tolist()
        require(len(opts)==2)
        r=episode(b,a,m,scorer=fast)
        first.append(int(brief(r,r['quality'])[2][0]))
        sets.append(opts)
    require(set(sets[0]).isdisjoint(sets[1]))
    out['goal']=dict(first=first,options=sets,both=all(j in opts for j,opts in zip(first,sets)))
    for key in REF:
        pair=worlds(base,key)
        out[key]=[]
        for w in pair:
            r=run(w,support(pair),3 if key=='joint' else 4,a)
            out[key].append(brief(r,r['quality']))
    return out


def history(folder,seed,build=prepare):
    m=Meter()
    a,refs=build(folder,seed,m)
    m.tick('training')
    practice=asdict(m.bill())
    m=Meter()
    records=[source(seed,i,a,refs,m) for i in range(16)]
    m.tick('verification')
    return dict(seed=seed,practice=practice,evaluation=asdict(m.bill()),rows=records)


def score(raw,margin,lower,cutlower,goals,worst):
    if min(raw-.8,margin-.05,goals-.75,.05-worst)<-1e-12:
        return 'fail'
    return 'pass' if min(lower,cutlower)>0 else 'inconclusive'


def report(data,origin=810000000,extra=(),size=16,blind=BLIND):
    require([x['seed'] for x in data]==list(range(101,109)))
    for h in data:
        require([z['base'] for z in h['rows']]==[origin+h['seed']*1000+i for i in range(size)])
    boot=np.random.default_rng(901).integers(8,size=(20000,8))
    def array(f):
        return np.array([[f(r) for r in h['rows']] for h in data],float)
    def ci(x,b=None):
        if b is None:
            b=x.mean(1)[boot].mean(1)
        return [float(x.mean()),*np.quantile(b,(.025,.975)).tolist()]
    out={'expected_adaptive':upper(4,0.),'expected_blind':schedule(4,direct=0.)[0]}
    def net(b):
        return b[0]-b[1]/1000
    def regret(k):
        return ci(array(lambda r:REF[k]-np.mean(list(map(net,r[k])))))
    out['regret']={k:regret(k) for k in REF}
    out['goals']=ci(array(lambda r:r['goal']['both']))
    for k in ('cut','planner_cut'):
        cases=[r[k] for h in data for r in h['rows'] if r[k]['matched']]
        out[k]=dict(matched=len(cases),comparisons=sum(r['target']['comparison'] for r in cases),
                    excess=ci(array(lambda r:r[k]['excess'])),
                    **{key:ci(array(lambda r:r[k].get(key,{}).get('loss',0.))) for key in ('target','sham')})
        for r in cases:
            for key in ('target','sham'):
                x=r[key]
                require(x['before']==x['restored'] and x['fee']==5 and
                        abs(x['loss']-net(x['before'])+net(x['after']))<1e-10)
            require(abs(r['excess']-r['target']['loss']+r['sham']['loss'])<1e-10)
    for k in VAR:
        for h in data:
            for rec in h['rows']:
                z=rec[k]
                require(z['live']==z['restored'] and z['buyer']['true_fit'] and not z['replay']['novel'])
                require(z['live']['quality']==z['restart']['quality'])
        raw={}
        gains={}
        for n in MODES+blind+('adaptive',)+extra:
            raw[n]=array(lambda r:r[k][n]['quality'])
            gains[n]=raw[n]-array(lambda r:r[k][n]['fee'])/1000
        best=max(blind,key=lambda n:gains[n].mean())
        samples=np.stack([gains[n].mean(1)[boot].mean(1) for n in blind])
        delta=ci(gains['live']-gains[best],gains['live'].mean(1)[boot].mean(1)-samples.max(0))
        out[k]=dict(best=best,delta=delta,quality={n:ci(q) for n,q in raw.items()},
                    net={n:ci(u) for n,u in gains.items()},
                    net_effects={n:ci(gains['live']-gains[n]) for n in gains if n!='live'},
                    oracle_gap=out['expected_adaptive'][1]-gains['live'].mean(),
                    history_net={n:u.mean(1).tolist() for n,u in gains.items()})
    criteria=[min(out[k]['quality']['live'][0] for k in VAR),
              min(out[k]['delta'][0] for k in VAR),min(out[k]['delta'][1] for k in VAR),
              out['cut']['excess'][1],out['goals'][0],max(s[0] for s in out['regret'].values())]
    out['criteria']=criteria
    out['verdict']=score(*criteria)
    return out


def structural(restart_lower,library_lower,harm_upper,edge):
    require(len(restart_lower)==len(library_lower)==2 and len(harm_upper)>=2)
    return bool(edge and min(restart_lower)>0 and min(library_lower)>0 and max(harm_upper)<.02)


if __name__=='__main__':
    if len(sys.argv)==2:
        print(json.dumps(report(list(map(json.loads,open(sys.argv[1])))),indent=2))
    else:
        for s in range(int(sys.argv[2]),int(sys.argv[3])):
            print(json.dumps(history(sys.argv[1],s),separators=(',',':')),flush=True)
