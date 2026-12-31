"""Paired quality, posterior projection error, censoring and timing by buyer."""
from math import comb,log,sqrt
from statistics import mean
import numpy as np
from .collect import file,read,host,ROOT
from .product import gram,TERMS
from .predict import NAMES
from work.route import digest,canonical,commit_once,require
from changeover.result import timing

BUYERS = ('passive','coverage','info','challenge')
STAGES = ('16','frozen','cold')


def metric(rows):
    q = [[v['credit'] for v in u] for u in rows]
    hits = [[v['hits'] if v['eligible'] else 0 for v in u] for u in rows]
    values = list(map(mean,zip(*q)))
    out = dict(q=values,hits=list(map(sum,zip(*hits))),credits=q,correct=hits,
               cluster=[[(u+v)/2 for u,v in zip(a,b)] for a,b in zip(q[:4],q[4:])],
               forfeits=sum(not v['eligible'] for u in rows for v in u))
    for j,label in [(1,'freeze'),(2,'reopen')]:
        at = [16 if h[0]>=104 else 32 if h[j]>=104 else None for h in hits]
        out[label] = dict(first=at,censored=at.count(None),capped=mean(n or 32 for n in at))
    return out


def latent(p,c,gr):
    # This diagnostic grants the conventional prior at evaluation only.
    v = p['bill']
    mu = np.array(v['marginal'])
    x = [0]+[i for i,(r,m) in enumerate(TERMS) if i and r in (9,25)]
    q = mu@gr[x]
    norm = float(mu@q[x])
    ret = {}
    for name,b in c['bill']['choices'].items():
        j = b['steps']
        err = float(gr[np.ix_(j,j)].mean()-2*q[j].mean()+norm)
        require(err>=-1.e-10,'projection')
        ret['random_pair' if name=='random' else name]=err
    ret.update(v['projection']['loss'])
    return dict(variance=v['projection']['variance'],excess=ret)


def evidence(t):
    caps=t['caps']
    rows = caps['32']['bill']['events']
    require(rows[:16]==caps['16']['bill']['events'],'future')
    return {tag:[mean((e['receipt']-e['prob'][j])**2 for e in rows[a:b])
                  for a,b in ((1,16),(16,32))]
                  for j,tag in enumerate(NAMES)}


def report(buyers=BUYERS):
    gmat = gram()
    source,table,bills,diagnosis = {},{},{},{}
    def take(stage,b):
        p = file(stage,b)
        source[p.name]=digest(p.read_bytes())
        return read(stage,b)
    for b in buyers:
        tapes = take('tapes',b)
        ref = take('grade-oracle',b)
        require(all(u['caps']['16']['ss']==u['caps']['32']['ss']==0 and
                    u['wrong_ss']>=512 for u in ref.values()),'reference')
        bills[b] = dict(buy=timing(t['cost'] for t in tapes.values()),
                    actions=sum(t['bill']['32']['actions'] for t in tapes.values()),
                    oracle=timing(t['cost'] for t in ref.values()))
        methods = {}
        for a in ('search','challenge','learned'):
            f,r = take(a,b),take('grade-'+a,b)
            methods[a] = f
            bills[b][a] = dict(fit=timing(q['cost'] for v in f.values() for q in v['caps'].values()),
                               grade=timing(v['cost'] for v in r.values()))
            for m in next(iter(r.values()))['caps']['16']:
                tag = b+'-'+('random_pair' if a=='learned' and m=='random' else m)
                require(tag not in table,'name')
                table[tag] = {k:metric([[v['caps'][t][m] for t in STAGES]
                               for (g,j),v in r.items() if j==k]) for k in host.LAWS}
            if a=='learned':
                for q,v in r.items():
                    for s in STAGES:
                        t = v['caps'][s]
                        require(t['live']==t['restore'] and
                                t['live']['values']==t['sham']['values'],'intervention')
        diagnosis[b] = {}
        for l in host.LAWS:
            rows = []
            for q,t in methods['learned'].items():
                if q[1]!=l:
                    continue
                item = dict(g=q[0],h=t['h'],brier=evidence(t))
                for n in ('16','32'):
                    z = t['caps'][n]
                    summary = latent(methods['search'][q]['caps'][n],z,gmat)
                    alt = methods['challenge'][q]['caps'][n]['bill']
                    require(abs(alt['ideal_mse']-summary['variance'])<1.e-9,'posterior')
                    summary['excess']['challenge'] = alt['excess']
                    summary['active']=len(z['bill']['active'])
                    summary['same_restart']=z['models']['fresh']['sha']==z['models']['live']['sha']
                    item[n] = summary
                rows.append(item)
            diagnosis[b][l]=rows
    m = len(table)
    M = len(host.LAWS)*(comb(m,2)+comb(2*m,2))
    points = {}
    for b in buyers:
        points[b]={}
        for l in host.LAWS:
            live=table[b+'-live'][l]['q']
            comp = {name[len(b)+1:]:s[l]['q'] for name,s in table.items()
                    if name.startswith(b+'-')}
            points[b][l]={tag:[100*(x-y) for x,y in zip(live,base)]
                          for tag,base in comp.items()}
            points[b][l]['frozen_against_cold']={tag:100*(live[1]-base[2])
                                                   for tag,base in comp.items()}
    return dict(methods=m,contrasts=M,clusters=4,radius=sqrt(2*log(40*M)/4),
                sources=source,table=table,bills=bills,diagnosis=diagnosis,
                live_points=points)


if __name__=='__main__':
    out=report()
    commit_once(ROOT/'result.json',canonical(out)+b'\n')
    print(out['methods'],out['contrasts'],out['radius'])
    for b in BUYERS:
        print(b,out['bills'][b]['actions'])
        for name in ('live','early','initial','shuffle','all_initial','all_live','same_initial',
                     'same_shuffle','random_pair','cut','fresh','project','challenge'):
            z = out['table'][b+'-'+name]
            print(name,*(round(z[k]['q'][i]*100,3) for k in host.LAWS[3:] for i in (0,2)))
