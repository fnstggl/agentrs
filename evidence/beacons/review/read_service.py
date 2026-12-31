"""Sweep service. Recreate state packets and verify every cumulative transaction."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
if __package__:
    from . import read_math as m,read_deploy as d,read_rings as r
else:
    import read_math as m,read_deploy as d,read_rings as r
check=m.check
POINTS=(4,8,16,32)
RUNS=dict(fresh=POINTS,cache=POINTS,increment=POINTS,early=(0,1,2),final=(32,))


def run(root):
    stats=Counter()
    total=Counter()
    storage=defaultdict(int)
    scores=defaultdict(Counter)
    table,h=r.catalog()
    bank=table.T.astype('u1').tobytes()
    check(m.sig(bank)==h,'catalog')
    rows=[m.read(root,name) for name in ('buy-sweep','base-sweep','service','grade-service')]
    for tape,base,service,grades in zip(*rows,strict=True):
        goal=m.goals(tape['g'],tape['k'])
        block=d.exercise(tape,goal)
        graphs={}
        check(service['sha']==tape['sha']==grades['sha']==base['sha'] and
              service['methods'].keys()==grades['arms'].keys()==RUNS.keys(),'link')
        raw=r.contributions(tape['x'],tape['y'])
        memo={}
        for n in POINTS:
            data=r.data(raw,n)
            p=r.posterior(data,table)
            memo[n]=(r.winner(p,table),r.packed(data),p)
        for method,points in RUNS.items():
            versions=service['methods'][method]
            results=grades['arms'][method]
            check(set(versions)==set(results)==set(map(str,points)),'deadlines')
            state=b''
            previous=0
            builds=[]
            fees=[]
            for n in points:
                brief=versions[str(n)]
                b=results[str(n)]
                builds.append(brief['build'])
                check(brief['cost']==m.total(*builds) and b['moves']==14*n and
                      brief['pre']==m.sig(state) and brief['prefix']==m.sig([
                            tape['x'][:n],tape['y'][:n]]),'request')
                check(b['cumulative']==m.total(brief['cost'],*fees,b['fee']),'cumulative')
                state=b''
                if n<4:
                    check(brief['spec']==[10,[]] and brief['work']=={},'early')
                else:
                    spec,packed,p=memo[n]
                    if method in ('cache','increment'):
                        state=bank
                    if method=='increment':
                        state+=packed
                    log=brief['work']
                    r.evidence(log,p)
                    start=previous if method=='increment' else 0
                    check(log['totals']==m.sig(packed) and log['start']==start and
                          log['used']==n-start and brief['spec']==spec,'state update')
                    if n>=16:
                        label='pool'+('-cold' if n==32 else '')
                        check(brief['raw']==base['arms'][label]['raw'],'pool')
                    check(brief['raw']==service['methods']['fresh'][str(n)]['raw'],'parity')
                check(len(state)==brief['storage'] and m.sig(state)==brief['post'],'state digest')
                storage[method]=max(storage[method],len(state))
                paid,f=d.evaluate(brief,block,graphs,stats)
                d.grade(tape,brief,n,paid,f,goal[-1],b,stats,fees)
                key=method+'-'+str(n)
                scores[key].update(sse=b['sse'],met=int(b['q']>=.95),
                                   cpu=b['cumulative']['cpu'],count=1)
                total[method]+=brief['build']['cpu']+b['fee']['cpu']
                previous=n
                fees.append(b['fee'])
    return dict(stats=stats,max_storage=storage,charges=total,series=scores)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(m.pack(run(ap.parse_args().root)).decode())
