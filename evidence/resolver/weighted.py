"""Measured probability errors, program costs and relaxation diagnostics."""
from math import comb,log,sqrt
from statistics import mean
import json
from changeover.result import timing
from .collect import read,ROOT,file,host
from .acquire import NAMES
from .result import BUYERS,STAGES,metric
from work.route import require,commit_once,digest,canonical

SCHEDULES=BUYERS+NAMES


def count(f):
    rows = [v for q in f.values() for v in q['caps'].values()]
    bills = [t['bill'] for t in rows]
    models = [m for t in rows for m in t['models'].values()]
    units = {tag:sum(t['work'][tag] for t in bills)
             for tag in ('offers','pairs','replacements')}
    units['warm_init']=sum(t['first']['evaluated'] for t in bills)
    return dict(**timing(v['cost'] for v in rows),counts=units,
        learned_triples=len(rows)*12*comb(122,3),
        conventional_triples=sum(t['population']['triples'] for t in bills),
        bytes=sum(x['bytes'] for x in models),slots=sum(len(m['w']) for m in models),
        zero=sum(sum(v==0 for v in m['w']) for m in models),
        max_cells=max(m['cells'] for m in models),max_ops=max(m['ops'] for m in models),
        exports=len(models),placements=sum(units.values()))


def rollup():
    previous=ROOT/'acquisition.json'
    old=json.loads(previous.read_bytes())
    sources={previous.name:digest(previous.read_bytes())}
    table,fees,loss,compare={},{},{},{}
    for b in SCHEDULES:
        f=read('distill',b)
        r=read('grade-distill',b)
        for a in ('distill','grade-distill'):
            p=file(a,b)
            sources[p.name]=digest(p.read_bytes())
        fees[b]=dict(fit=count(f),grade=timing(u['cost'] for u in r.values()))
        for t in r.values():
            for q in t['caps'].values():
                require(q['weighted']==q['wrestore'] and
                        q['weighted']['values']==q['wsham']['values'],'cut')
        for m in next(iter(r.values()))['caps']['16']:
            tag=b+'-distill_'+m
            require(tag not in old['table'] and tag not in table,'label')
            table[tag]={k:metric([[u['caps'][s][m] for s in STAGES] for (g,l),u in r.items() if l==k])
                        for k in host.LAWS}
        loss[b]={k:[{n:{name:plan['loss'] for name,plan in v['bill']['programs'].items()}
                      for n,v in q['caps'].items()} for (g,j),q in f.items() if j==k] for k in host.LAWS}
        compare[b]={}
        for k in host.LAWS:
            live=table[b+'-distill_weighted'][k]['q']
            others={tag[len(b)+1:]:q[k]['q'] for tag,q in (old['table']|table).items() if tag.startswith(b+'-')}
            compare[b][k]={m:[100*(x-y) for x,y in zip(live,z)] for m,z in others.items()}
            compare[b][k]['frozen_vs_cold']={m:100*(live[1]-z[2]) for m,z in others.items()}
    total=old['methods']+len(table)
    M=len(host.LAWS)*(comb(total,2)+comb(2*total,2))
    return dict(sources=sources,table=table,bills=fees,relaxed_mse=loss,points=compare,
                methods=total,comparisons=M,radius=sqrt(2*log(40*M)/4),clusters=4)


if __name__=='__main__':
    z=rollup()
    commit_once(ROOT/'weighted.json',canonical(z)+b'\n')
    print(z['methods'],z['comparisons'],z['radius'])
    for b in SCHEDULES:
        print(b,round(z['bills'][b]['fit']['cpu'],3))
        for k in host.LAWS[3:]:
            t = z['table'][b+'-distill_weighted'][k]
            row=z['points'][b][k]
            print(k,*(round(t['q'][i]*100,3) for i in (0,2)),
                  *(round(row[m][0],3) for m in ('live','distill_six','distill_width','distill_known',
                                              'distill_broad','distill_wcut')),
                  round(row['frozen_vs_cold']['distill_broad'],3))
