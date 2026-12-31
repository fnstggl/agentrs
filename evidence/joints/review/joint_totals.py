"""Audit summary identities and the group-level contrast family."""
from itertools import combinations, product
from math import sqrt,log,fsum
from pathlib import Path
import json
import sys
if __package__:
    from . import joint_history as h
else:
    import joint_history as h
s=h.s
require=s.require
METHODS=('start','map','project','challenge','oracle')
STAGES=('16','frozen','32')
TRIALS=[(a,t) for a in METHODS for t in STAGES]


def close(x,y):
    return abs(x-y)<1e-11


def check_times(amounts,stored):
    obs=h.timing(amounts)
    require(close(obs['cpu'],stored['cpu']) and close(obs['wall'],stored['wall'])
            and obs['peak_kib']==stored['kib'] and obs['max_cpu']==stored['peak'],'times')


def inspect(folder):
    blob=(folder/'pilot.json').read_bytes()
    report=json.loads(blob)
    require(blob==s.canonical(report)+b'\n' and report['clusters']==8,'format')
    goals=h.read(folder,'goals')
    hashes={'goals':s.sha(h.rawfile(folder,'goals').read_bytes())}
    require(report['exclusions']=={str(g):goals[g,'Mesh']['excluded'] for g in s.GROUPS},
            'reported exclusions')
    contrasts={}
    cost={}
    heads=0
    for b in s.BUYERS:
        tables=['tapes','replay','fit','grade']
        tapes,replay,fit,grade=(h.read(folder,t,b) for t in tables)
        hashes.update({t+'-'+b:s.sha(h.rawfile(folder,t,b).read_bytes()) for t in tables})
        buyer=report['buyers'][b]
        require(buyer['actions']==sum(s.tariff(row['data']['x'])['actions'] for row in tapes.values())
                and buyer['forecasts']==1280
                and buyer['missed']==sum(not h.eligible(row['cost']) for row in tapes.values()),'exposure')
        prices=buyer['cost']
        check_times([r['cost'] for r in tapes.values()],prices['purchase'])
        check_times([r['cost'] for r in replay.values()],prices['replay'])
        check_times([r['arms'][m][t]['cost'] for r in grade.values() for m,t in TRIALS],
                    prices['refit_and_execute'])
        for m in METHODS:
            check_times([r['arms'][m][q]['cost'] for r in fit.values() for q in ('16','32')],prices[m])
        cost[b]=dict(case_cpu=sum(v['cpu'] for v in prices.values()),actions=buyer['actions'],
              setup_cpu=sum(q['cost']['cpu'] for sub in ('tapes','replay','fit')
                            for q in json.loads((folder/f'{sub}-{b}-setup.json').read_bytes())))
        for law in s.LAWS:
            logged=buyer['outcomes'][law]
            rows=[grade[g,law] for g in s.GROUPS]
            sent=1-sum((20-2*v)**2 for g in s.GROUPS for v in goals[g,law]['truth'])/(8*256*400)
            require(close(sent,logged['sentinel']),'opposite outcome')
            cells=logged['cells']
            require(set(cells)=={m+'-'+t for m,t in TRIALS},'complete treatment set')
            for m in METHODS:
                change=sum(q['arms'][m]['16']['head']!=q['arms'][m]['frozen']['head'] for q in rows)
                require(change==logged['head_changes'][m],'refit change')
                heads+=change
            means={}
            for m,t in TRIALS:
                label=m+'-'+t
                c=cells[label]
                arm=[q['arms'][m][t] for q in rows]
                points=[v['q'] for v in arm]
                means[label]=fsum(points)/8
                require(points==c['q'] and close(c['mean'],means[label]) and
                        close(c['long'],fsum(v['long'] for v in arm)/8) and
                        c['solved']==sum(i>=.97 for i in points) and
                        c['invalid']==sum(not q['within'] for q in arm),'cell')
            for u,v in combinations(TRIALS,2):
                if (u[1]=='16')==(v[1]=='16'):
                    a,c=('-'.join(x) for x in (u,v))
                    contrasts[b,law,a,c]=means[a]-means[c]
    require(hashes==report['sources'],'source hashes')
    count=len(contrasts)
    radius=sqrt(log(40*count)/4)
    require(close(report['radius'],radius) and len(report['contrasts'])==count,'simultaneous bound')
    vacuous=0
    for b,law,left,right,mean,lo,hi in report['contrasts']:
        diff=contrasts.pop((b,law,left,right))
        require(close(mean,diff) and close(lo,max(-1,diff-radius)) and
                close(hi,min(1,diff+radius)),'paired difference')
        vacuous+=int(lo==-1 and hi==1)
    require(not contrasts,'missing contrast')
    return dict(report=s.sha(blob),all_comparisons=count,unrestricted=vacuous,radius=radius,
        changed_heads=heads,available_heads=800,recorded=cost)


if __name__=='__main__':
    print(s.canonical(inspect(Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints'))).decode())
