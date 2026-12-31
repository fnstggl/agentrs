"""Build pilot comparisons and conservative group-level bounds from application records."""
import itertools
from math import sqrt,log
from statistics import mean
from .records import BUYERS, NAMES, ROOT, canonical, commit_once, digest, path, read, require


def work(costs):
    return dict(cpu=sum(c['cpu'] for c in costs),wall=sum(c['wall'] for c in costs),
                kib=max(c['kib'] for c in costs),peak=max(c['cpu'] for c in costs))


def report():
    outputs = {}
    trials = [('start','16'),('map','16'),('project','16'),('challenge','16'),('oracle','16')]
    later = [(a,s) for a,_ in trials for s in ('frozen','32')]
    groups = list(range(340200,340208))
    all_cases = len(NAMES)*len(BUYERS)*(10+45)
    radius = sqrt(2*log(2*all_cases/.05)/len(groups))
    sources,contrasts = {},[]
    goals = read('goals')
    for b in BUYERS:
        src = [s+'-'+b for s in ('tapes','fit','grade','replay')]
        for tag in src:
            sources[tag] = digest(path(tag).read_bytes())
        t,f,g,r = map(read,src)
        for key in t:
            require(t[key]['sha']==g[key]['sha']==r[key]['sha']==f[key]['sha'],'lineage')
            require(goals[key]['digest']==g[key]['goals'],'pool')
            for a,s in trials+later:
                item = g[key]['arms'][a][s]
                program = f[key]['arms'][a]['16' if s=='frozen' else s]
                require(item['hash']==program['hash']==digest(program['raw'].encode()),'program')
                require(item['within'] or item['q']==0,'failure')
        cost = {tag:work([u['cost'] for u in v.values()]) for tag,v in [('purchase',t),('replay',r)]}
        cost['refit_and_execute'] = work([row['arms'][a][s]['cost'] for row in g.values()
                                         for a,s in trials+later])
        for a,_ in trials:
            cost[a] = work([row['arms'][a][s]['cost'] for row in f.values() for s in ('16','32')])
        monitors = [v['data']['events'] for v in t.values()]
        outcomes = {}
        for k in NAMES:
            scores = [g[j,k]['arms'] for j in groups]
            cells = {}
            for a,s in trials+later:
                q = [m[a][s]['q'] for m in scores]
                cells[a+'-'+s] = dict(q=q,mean=mean(q),long=mean(m[a][s]['long'] for m in scores),
                    solved=sum(v>=.97 for v in q),invalid=sum(not m[a][s]['within'] for m in scores))
            for col in (trials,later):
                for u,v in itertools.combinations(col,2):
                    a,c = '-'.join(u),'-'.join(v)
                    delta = mean(i-j for i,j in zip(cells[a]['q'],cells[c]['q'],strict=True))
                    contrasts.append([b,k,a,c,delta,max(-1.,delta-radius),min(1.,delta+radius)])
            changes = {a:sum(m[a]['16']['head']!=m[a]['frozen']['head'] for m in scores)
                       for a,_ in trials}
            outcomes[k] = dict(cells=cells,head_changes=changes,
                sentinel=mean(g[j,k]['sentinel'] for j in groups))
        outputs[b] = dict(cost=cost,outcomes=outcomes,actions=sum(v['bill']['32']['actions']
                          for v in t.values()),forecasts=sum(map(len,monitors)),
                          missed=sum(not v['within'] for v in t.values()))
    require(len(contrasts)==all_cases,'family')
    return dict(buyers=outputs,contrasts=contrasts,radius=radius,
                exclusions={str(j):goals[j,'Mesh']['excluded'] for j in groups},
                clusters=len(groups),sources=dict(sources,goals=digest(path('goals').read_bytes())))


if __name__=='__main__':
    result = report()
    commit_once(ROOT/'pilot.json',canonical(result)+b'\n')
    print('radius',result['radius'],'excluded',sum(map(len,result['exclusions'].values())))
    for b,table in result['buyers'].items():
        print(b,table['actions'],table['missed'])
        for k,d in table['outcomes'].items():
            print(k,' '.join(a+' '+'/'.join('%.3f'%(100*d['cells'][a+'-'+s]['mean'])
                 for s in ('16','frozen','32')) for a in ('start','map','project','challenge','oracle')))
