"""Early action grid and main-decision comparisons. No refitting of bought policies."""
import math
from statistics import mean
from lab.council import build
from .interface import NATURAL
from .records import read,measure,archive,require,canonical,commit_once,ROOT,NAMES
from .grade import scores

DOSES = {0:'zero',100:'few',1000:'medium',10000:'two'}
GRID = [0,1,2,4,8,16,22,176,352]
RADIUS = math.sqrt(2*math.log(2*100000/.05)/8)


def prior(tape,goal):
    raw = build(False,[NATURAL]).dump()
    x,y = tape['x'],tape['y']
    report = {}
    for n in (1,2):
        row,cost = measure(scores,raw,x[:n],y[:n],goal,True)
        report[n] = dict(row,cost=cost)
    return report


def estimate(tape,goal,observed):
    heads = prior(tape,goal)
    q0 = 1-mean((z/100-.5)**2 for w in goal['p'] for z in w)
    rows = {}
    for n,t in observed.items():
        later = t['arms']['live']
        q = [q0]*5+[heads[1]['q'],heads[2]['q'],later['16']['q'],later['32']['q']]
        k = next((i for i,v in zip(GRID,q) if v>=.97),None)
        rows[n] = dict(prefix=t['sha'],q=q,gain=[v-q0 for v in q],first=k,
                       capped=352 if k is None else k)
    return dict(g=tape['g'],k=tape['k'],heads=heads,grid=GRID,doses=rows)


def effect(row):
    d = mean(row)
    return dict(delta=row,mean=d,lo=max(-1.,d-RADIUS),hi=min(1.,d+RADIUS),
                losses=sum(f<0 for f in row),harm=sum(f<-.02 for f in row))


def run():
    data = {n:read('smoothgrade-'+b) for n,b in DOSES.items()}
    purchases = {n:read('tapes-'+b) for n,b in DOSES.items()}
    goals = read('goals')
    for n in DOSES:
        for key,v in purchases[n].items():
            require(v['sha']==data[n][key]['sha'] and all(
                v[s][:2]==purchases[0][key][s][:2] for s in ('x','y')),'policy path')
    archive('curve',lambda g,k:estimate(purchases[0][g,k],goals[g,k],
                                       {n:rows[g,k] for n,rows in data.items()}))
    curves = read('curve')
    sources = {tag:read(tag+'-two') for tag in ('smoothgrade','evaluated','grade','checks','competition')}
    table = {}
    for k in NAMES:
        keys = [(g,k) for g in range(375500,375508)]
        doses = {}
        for n in DOSES:
            units = [curves[key]['doses'][str(n)] for key in keys]
            doses[n] = dict(q=[mean(v) for v in zip(*(r['q'] for r in units))],
                            solved=sum(v['first'] is not None for v in units),
                            cost=mean(v['capped'] for v in units))
        live = sources['smoothgrade']
        comparisons = {}
        for tag,d in sources.items():
            for key in keys:
                require(d[key]['sha']==live[key]['sha'],'unmatched actions')
            for method,caps in d[keys[0]]['arms'].items():
                for cap in caps:
                    delta = [live[key]['arms']['live'][cap]['q']-
                             d[key]['arms'][method][cap]['q'] for key in keys]
                    comparisons[f'{tag}/{method}/{cap}'] = effect(delta)
        table[k] = dict(doses=doses,comparisons=comparisons)
    result = dict(radius=RADIUS,required_for_two_points=math.ceil(2*math.log(2*100000/.05)/.02**2),
                  cases=table)
    commit_once(ROOT/'contrasts.json',canonical(result)+b'\n')


if __name__=='__main__':
    run()
