"""Evaluator only. Decompose a fitted rule, without selecting any contestant."""
from itertools import product
from collections import defaultdict
import sys
import numpy as np
from work.route import canonical,commit_once,require
from .collect import read,measure,ROOT
from . import host
from lab.allot import build,execute,refit


def cell(tape,fit,graded,arm):
    g,k = tape['g'],tape['k']
    s = host.site(g,k)
    d = tape['data']
    x,y = d['x'],d['y']
    goal = host.goals(g)
    target = [host.clean(s,w) for w in goal]
    actual = np.array([host.matches(s,w) for w in x+goal])
    output = {}
    for n in (16,32):
        m = fit['caps'][str(n)]['models'][arm]
        for i,j,h in product(range(2),repeat=3):
            kind = k if h else m['kind']
            v = [s['v'][a] if b else m['v'][a] for a,b in enumerate((i,j))]
            z = execute(build(kind,v).dump(),x+goal)
            direct = s['sign']*(s['offset']+s['scale']*z[32:])
            for label,limit in ([('16',16),('frozen',32)] if n==16 else [('cold',32)]):
                head = refit(z[:limit],y[:limit])
                hits = int((abs(head[0]+head[1]*z[32:]-target)<=.9).sum())
                if i+j+h==0:
                    require(hits==graded['caps'][label][arm]['hits'],'record')
                output.setdefault(label,{})[f'{i}{j}{h}'] = dict(
                    hits=hits,perfect_head=int((abs(direct-target)<=.9).sum()),
                    evidence=int((z[:limit]==actual[:limit]).sum()),
                    slope=float(head[1]),intercept=float(head[0]))
    return dict(g=g,k=k,results=output)


def run(name,buyer,arm):
    d,f,z = (read(stage,buyer) for stage in ('tapes',name,'grade-'+name))
    out = []
    summary = defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:np.zeros(3,dtype=int))))
    for (g,k),r in d.items():
        if k not in host.LAWS[3:]:
            continue
        v,c = measure(cell,r,f[g,k],z[g,k],arm)
        out.append(dict(**v,cost=c))
        for label,rows in v['results'].items():
            for code,r in rows.items():
                summary[k][label][code] += [r['hits'],r['perfect_head'],r['evidence']]
    table = {k:{n:{code:a.tolist() for code,a in rows.items()} for n,rows in v.items()}
             for k,v in summary.items()}
    print(buyer,arm,table)
    commit_once(ROOT/f'swaps-{buyer}-{arm}.json',canonical(dict(table=table,cases=out))+b'\n')


if __name__=='__main__':
    run(*sys.argv[1:])
