"""Service state and fresh lexicographic completion by direct finite enumeration."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import permutations
import math
from pathlib import Path
import numpy as np
if __package__:
    from . import read_deploy as d
else:
    import read_deploy as d

m,o=d.m,d.o
check=m.check
TIMES={k:(4,8,16,32) for k in ('fresh','cache','increment','direct')}
TIMES.update(early=(0,1,2),final=(32,))


@lru_cache(maxsize=2)
def table(mode):
    return np.array(list(m.index(mode)[0]),dtype='<u4').tobytes()


def rebuild(t,n,arm,state):
    if arm=='early':
        return [0,[]],{},b''
    spec,log=o.decode(t['x'][:n],t['y'][:n])
    mode=spec[0]
    if arm in ('fresh','final'):
        return spec,log,b''
    if mode<2:
        return spec,dict(control=mode),b''
    p=log['partial']
    new=table(mode) if arm in ('cache','increment') else b''
    offset=0
    if arm=='increment':
        if state:
            offset=state[8280]
            check(all(not a or a==b for a,b in zip(state[8281:],p,strict=True)),'carried positions')
        new+=bytes([log['pairs'],*p])
    out=dict(before=offset,decoded=log['pairs']-offset,known=sum(map(bool,p)),partial=p,
             candidates=0 if state else 2070)
    return spec,out,new


def first(mode,p,y):
    """Enumerate complete local coordinates. Count DFS visits by prefix multiplicity."""
    keys=sorted(k for k in set(m.BASIS) if not p[k])
    check(len(keys)<=3 and all(m.BASIS.index(k)<m.BASIS.index(l)
          for k,l in zip(keys,keys[1:])),'partial scope')
    free=sorted(set(range(1,49)).difference(p))
    check(len(free)==p.count(0),'partial bijection')
    choices=np.asarray(list(permutations(free,len(keys))),dtype='i4')
    positions=np.tile(p,(len(choices),1))
    positions[:,keys]=choices
    values=np.concatenate([m.signals(mode,q[:,m.BASIS])
                           for q in np.array_split(positions,math.ceil(len(positions)/4096))])
    same=values==(np.asarray(y[2])^y[0][0])
    good=same.all(1)
    check(good.any(),'no valid placement')
    i=int(good.argmax())
    fail=np.where(good,32,(~same).argmax(1))
    visits=bad=0
    for j in range(32):
        used=len(set(m.BASIS[:j+1]).intersection(keys))
        multiplicity=math.perm(len(free)-used,len(keys)-used)
        reps=fail[:i+1:multiplicity]
        visits+=int((reps>=j).sum())
        bad+=int((reps==j).sum())
    chosen=positions[i].tolist()
    remaining=iter(sorted(set(free).difference(chosen)))
    return [mode,[v or next(remaining) for v in chosen]],[visits,bad],int(good.sum())


def verify(t,issue,grade,n,goal,truth,memo,stats,fees):
    check(issue['prefix']==m.sha([t['x'][:n],t['y'][:n]]),'fit seal')
    paid,f=d.lookup(issue,t,goal,memo,stats)
    brief=dict(issue,cost=m.total(issue['cost'],*fees))
    values=d.score(t,brief,grade,n,paid,f,truth,stats)
    check(grade['moves']==sum(len(x)+2 for x in t['x'][:n]),'moves')
    err=[int(np.count_nonzero((np.asarray(x)^grade['head'])!=y))
         for x,y in zip(paid[:n],t['y'][:n],strict=True)]
    check(sum(err)==values[4],'paid objective')
    stats.update(releases=1)
    return err


def service(root):
    stats=Counter()
    totals=defaultdict(Counter)
    deadlines=defaultdict(dict)
    sources=[m.read(root,v) for v in ('buy-one','fit-one','service','grade-service')]
    for t,baseline,fit,report in zip(*sources,strict=True):
        spec,h=o.validate(t,stats)
        changed=spec[0]>=2
        check(t['sha']==baseline['sha']==fit['sha']==report['sha'] and
              fit['methods'].keys()==report['arms'].keys()==TIMES.keys(),'service linkage')
        goal=m.goals(t['g'])
        truth=m.simulate(spec,goal)^h
        memo,parity={},{}
        for name,times in TIMES.items():
            calls=fit['methods'][name]
            grades=report['arms'][name]
            check(calls.keys()==grades.keys()==set(map(str,times)),'deadlines')
            fees=[]
            builds=[]
            state=b''
            for n in times:
                title=name+'/'+str(n)
                issue,grade=calls[str(n)],grades[str(n)]
                wanted,log,data=rebuild(t,n,name,state)
                check(issue['spec']==wanted and issue['work']==log and issue['pre']==m.sha(state)
                      and issue['post']==m.sha(data) and issue['storage']==len(data),'transition')
                state=data
                builds.append(issue['build'])
                check(issue['cost']==m.total(*builds) and
                      grade['cumulative']==m.total(issue['cost'],*fees,grade['fee']),'bill')
                errs=verify(t,issue,grade,n,goal,truth,memo,stats,fees)
                fees.append(grade['fee'])
                check(parity.setdefault(n,issue['raw'])==issue['raw'],'cached bytes')
                if n in (16,32):
                    rival=baseline['arms']['decode' if n==16 else 'decode-cold']
                    check(issue['raw']==rival['raw'],'panel release')
                if n>=4:
                    check(not any(v and (j!=2 or n!=4 or not changed) for j,v in enumerate(errs)),
                          'unexpected earlier contradiction')
                    if changed and name=='fresh' and n==4:
                        _,_,valid=first(wanted[0],log['partial'],t['y'])
                        deadlines[t['k']][str(t['g'])]=[errs[2],valid]
                agg=totals[title]
                agg.update(n=1,changed=int(changed),hits=grade['hits'],wrong=sum(errs),
                           changed_hits=grade['hits']*int(changed),mismatch=int(any(errs)),
                           cpu=grade['cumulative']['cpu'],decoded=log.get('decoded',0),
                           scanned=log.get('candidates',0))
                agg['max_storage']=max(agg['max_storage'],len(state))
    return dict(stats=stats,totals=totals,four_errors_and_possible_placements=deadlines)


def fresh(root):
    stats=Counter()
    totals=defaultdict(Counter)
    pairs=defaultdict(dict)
    for t,gr in zip(*(m.read(root,v,806400) for v in ('completion','grade-completion')),strict=True):
        spec,h=m.device(t['g'],t['k'])
        x,y=t['x'],t['y']
        plan=o.sequence(t,'one')[0][:8]
        tests=[w for w,_ in plan]
        target=[[v^h for v in row] for row in m.tape(spec,tests)]
        check(m.canonical([x,y])==m.canonical([tests,target]) and t['sha']==m.sha([x,y])==gr['sha']
              and t['events']==[m.sha([x[:j],y[:j],w]) for j,w in enumerate(tests)],'fresh orders')
        check((t['orders'],t['moves'],t['keys'])==(8,216,200) and t['ok']==m.eligible(t['cost']),
              'fresh tariff')
        stats.update(tapes=1,orders=8,moves=216,keys=200,replies=200,buy_cpu=t['cost']['cpu'])
        goal=m.goals(t['g'])
        truth=m.simulate(spec,goal)^h
        memo={}
        check(t['arms'].keys()==gr['arms'].keys()=={'feasible','sorted'} and all(
              t['arms'][v].keys()==gr['arms'][v].keys()=={'4','8'} for v in t['arms']),'arms')
        for n in (4,8):
            guess,log=o.decode(x[:n],y[:n])
            rec={}
            for arm in ('sorted','feasible'):
                need=guess
                visits=[]
                if guess[0]>=2 and arm=='feasible':
                    need,visits,valid=first(guess[0],log['partial'],y)
                issue=t['arms'][arm][str(n)]
                grade=gr['arms'][arm][str(n)]
                check(issue['work']==log and issue['spec']==need and issue['visits']==visits,
                      'lexicographic placement')
                errors=verify(t,issue,grade,n,goal,truth,memo,stats,[])
                check(errors==grade['paid'] and (not any(errors) or
                      (arm=='sorted' and n==4 and errors[2]==sum(errors))),'paid response')
                bucket=totals[f"{t['k']}/{arm}/{n}"]
                bucket.update(n=1,hits=grade['hits'],paid=sum(errors),mismatch=int(any(errors)),
                              visits=sum(visits[:1]),rejections=sum(visits[1:]),
                              cpu=m.total(issue['cost'],grade['fee'])['cpu'])
                rec[arm]=(grade['hits'],sum(errors))
            if guess[0]>=2:
                pairs[f"{t['k']}/{n}"][str(t['g'])]=[
                    rec['sorted'][1],valid,rec['feasible'][0]-rec['sorted'][0]]
    return dict(stats=stats,totals=totals,sorted_errors_placements_delta_hits=pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    root=p.parse_args().root
    print(m.canonical(dict(service=service(root),fresh=fresh(root))).decode())
