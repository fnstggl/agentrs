"""Reconstruct every priced grade and timing agreement on four purchases."""
from math import comb,log,sqrt
from itertools import combinations
from work.route import require,canonical,digest,commit_once
from .collect import host,read,ROOT,file,measure
from allot.report import metric,timing

BUYERS = ('passive','coverage','committee','challenge')
STAGES = ('16','frozen','cold')


def edges(v):
    undirected,directed = set(),set()
    for i,j in combinations(range(24),2):
        for a in range(2):
            for b in range(2):
                if v[i][a]==v[j][b]:
                    undirected.add((i,j))
                    directed.add((i,j,a,b))
    return undirected,directed


def report():
    sources,table,truth,details,cost = {},{},{},{},{}
    def take(s,b):
        p = file(s,b)
        sources[p.name] = digest(p.read_bytes())
        return read(s,b)
    for b in BUYERS:
        x,t = take('tapes',b),take('grade-oracle',b)
        cost[b] = dict(buy=timing(d['cost'] for d in x.values()),
                       oracle=timing(d['cost'] for d in t.values()),
                       actions=sum(d['bill']['32']['actions'] for d in x.values()))
        truth[b] = {k:[sum(z['caps'][str(n)]['hits'] for (g,j),z in t.items() if j==k)
                    for n in (1,2,4,8,16,32)] for k in host.LAWS}
        for a in (('search',b) if b=='challenge' else ('search',)):
            records,grades = take(a,b),take('grade-'+a,b)
            cost[b][a] = dict(fit=timing(c['cost'] for r in records.values() for c in r['caps'].values()),
                              grade=timing(z['cost'] for z in grades.values()))
            for m in next(iter(grades.values()))['caps']['16']:
                tag = b+'-'+m
                require(tag not in table,'arm')
                table[tag],details[tag] = {},{}
                for k in host.LAWS:
                    keys = [q for q in grades if q[1]==k]
                    rows = [[grades[q]['caps'][s][m] for s in STAGES] for q in keys]
                    table[tag][k] = metric(rows)
                    if k in host.LAWS[:3]:
                        continue
                    traces = []
                    for q,stages in zip(keys,rows):
                        eq,orders = edges(host.site(*q)['pairs'])
                        info = []
                        for n in ('16','32'):
                            model = records[q]['caps'][n]['models'][m]
                            correct = model['kind']==k
                            cd = od = None
                            if model['kind'] in host.LAWS[3:]:
                                c,o = edges(model['v'])
                                cd,od = len(eq^c),len(orders^o)
                            exact = correct and (cd==0 if k=='Coupled' else od==0)
                            info.append(dict(mode=model['kind'],right=correct,
                                        conflict_error=cd,directed_error=od,exact=exact))
                        aligned = []
                        target = t[q]['caps']['32']['values']
                        for d,n in zip(stages,(16,32,32)):
                            real = target[:n]+target[32:]
                            good = [int(u==v) for u,v in zip(d['values'],real,strict=True)]
                            aligned.append([sum(good[:n]),sum(good[n:])])
                        traces.append(dict(profiles=info,agreements=aligned))
                    details[tag][k] = traces
    m = len(table)
    M = 5*(comb(m,2)+comb(2*m,2))
    diff = {a:{k:[(u-v)/10.24 for u,v in zip(t['hits'],table['challenge-challenge'][k]['hits'])]
               for k,t in r.items()} for a,r in table.items()}
    return dict(sources=sources,methods=m,M=M,radius=sqrt(log(40*M)/4),summary=table,
                decisions=details,oracle=truth,clocks=cost,points_minus_challenge=diff)


if __name__=='__main__':
    out,c = measure(report)
    commit_once(ROOT/'result.json',canonical(out)+b'\n')
    print(c,out['methods'],out['M'],out['radius'])
    for b,info in out['clocks'].items():
        print(b,info['actions'],info['buy']['cpu'],{a:r['fit']['cpu'] for a,r in info.items()
                if isinstance(r,dict) and 'fit' in r})
    for a,d in out['summary'].items():
        if a.split('-')[-1] in ('local','challenge'):
            print(a,*(d[k]['hits'] for k in host.LAWS[3:]), [[sum(s['profiles'][i]['exact']
                 for s in out['decisions'][a][k]) for i in (0,1)] for k in host.LAWS[3:]])
