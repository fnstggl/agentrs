"""Bind one rank-only fragment using six local words and no inherited readout."""
import math
import sys
import numpy as np
from lab.council import build,execute,LEVELS
from .packet import unpack
from .interface import NATURAL,history,prices
from .rival import solve_report
from .challenge import solve
from .records import measure,digest,read,archive,require,canonical,eligible

FIRST = 376500


def add(*items):
    return dict(cpu=sum(t['cpu'] for t in items),wall=sum(t['wall'] for t in items),
                kib=max(t['kib'] for t in items))


def bind(p,ranks):
    inverse = [p.index(j) for j in NATURAL]
    return [[row[j] for j in inverse] for row in ranks]


def likelihood(raw,x,y):
    z = execute(raw,x)
    prob = LEVELS[:,z.ravel()]
    ll = np.log(np.where(np.ravel(y),prob,1-prob)).sum(1)
    return float(np.logaddexp.reduce(ll)-math.log(len(ll)))


def fit_one(packet,x,y,p,baseline,marginal,gate=True):
    if packet is None:
        return dict(raw=baseline,accept=False,bytes=0)
    ranks = bind(p,unpack(packet))
    raw = [build(t,ranks).dump() for t in (False,True)]
    log = [likelihood(item,x,y) for item in raw]
    evidence = float(np.logaddexp(*log)-math.log(2))
    accept = not gate or evidence>marginal+math.log(2)
    appeal = log[1]>log[0]
    return dict(raw=raw[appeal] if accept else baseline,accept=accept,appeal=appeal,
                bytes=len(packet),ll=log,evidence=evidence,sha=digest(packet))


def cold(x,y,p,strong):
    logical = [[p.index(t) for t in w] for w in x]
    if strong:
        d = solve(logical,y)
        a,v,work = d['appeal'],d['ranks'],d['work']
    else:
        (a,v),work = solve_report(logical,y)
    return dict(raw=build(a,bind(p,v)).dump(),work=work)


def receiver(tape,messages):
    p,x,y = [tape[k] for k in ('p','x','y')]
    history(x,y,6)
    require(sorted(p)==NATURAL and p[0]==0,'slots')
    require(tape['prices']==prices(6) and tape['sha']==digest(canonical([p,x,y])),'input')
    baseline,fee = measure(cold,x,y,p,False)
    alternate,charge = measure(cold,x,y,p,True)
    args = x,y,p,baseline['raw'],baseline['work']['log_evidence']
    arms = {'none':dict(baseline,cost=fee),'challenge':dict(alternate,cost=charge)}
    def run(label,packet,gate=True):
        rec,cost = measure(fit_one,packet,*args,gate)
        arms[label] = dict(rec,fee=cost,cost=add(fee,cost))
    run('deleted',None)
    require(arms['none']['raw']==arms['deleted']['raw'],'no message')
    for name,group in messages.items():
        for variant,raw in group.items():
            key = name+'-'+variant
            run(key,bytes.fromhex(raw))
            run(key+'-open',bytes.fromhex(raw),False)
        run(name+'-restore',bytes.fromhex(group['intact']))
        require(arms[name+'-intact']['raw']==arms[name+'-restore']['raw'],'restore')
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],arms=arms)


def grade(tape,record,goals):
    from .grade import scores
    require(record['sha']==tape['sha'] and tape['prices']==prices(6),'link')
    require(all((t['g'],t['k'])==(tape['g'],tape['k']) for t in [record,goals]),'physical case')
    arms = {}
    for label,v in record['arms'].items():
        ok = eligible(tape['cost'],10) and eligible(v['cost'])
        item,fee = measure(scores,v['raw'],tape['x'],tape['y'],goals,ok)
        arms[label] = dict(item,cost=fee)
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],arms=arms)


def run(b,stage):
    require(b in ['fixed','active'],'buyer')
    tapes = read('rec-'+b,FIRST)
    if stage=='fit':
        messages = {(g+1000,k):{name:v['messages'] for name,v in row['items'].items()}
                    for (g,k),row in read('packets').items()}
        archive('recfit-'+b,lambda g,k:receiver(tapes[g,k],messages[g,k]),first=FIRST)
    else:
        require(stage=='grade','stage')
        records,goals = read('recfit-'+b,FIRST),read('rec-goals',FIRST)
        archive('recgrade-'+b,lambda g,k:grade(tapes[g,k],records[g,k],goals[g,k]),first=FIRST)


if __name__=='__main__':
    run(*sys.argv[1:])
