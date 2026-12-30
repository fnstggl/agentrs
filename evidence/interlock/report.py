"""Descriptive development contrasts. Never a promotion receipt."""
from itertools import product
from pathlib import Path
import json
import math
import numpy as np
from work.route import require, digest, canonical
from .gate import interval, STRUCTURE
from .host import KINDS

BASE=Path(__file__).parent
GROUPS=range(20,28)


def load(name):
    data=(BASE/(name+'.jsonl')).read_bytes()
    return [json.loads(s) for s in data.splitlines()]


def key(r):
    return r['group'],r['side'],r['kind']


def paired(table, a, b):
    return np.array([sum(r[a]-r[b] for r in table[i:i+2])/256 for i in range(0,16,2)])


def report():
    base,fix,late,post,training,priors=map(load,('rows','follow','late','postlate','training','priors'))
    for rows,kinds in ((base,KINDS),(fix,KINDS),(late,STRUCTURE),(post,STRUCTURE)):
        require(list(map(key,rows))==list(product(GROUPS,range(2),kinds)),'order')
    for a,b in zip(base,fix,strict=True):
        require(a['live']==a['identity'] and b['ask']['live']==b['ask']['identity'],'identity')
        require(a['charge']==b['ask']['units']==320 and len(b['ask']['pre'])==24,'charge')
        for n in ('16','32'):
            for r in (a,b['ask']):
                s=r['caps'][n]['score']
                require(s['live']==s['identity']==s['restore']==s['sham'],'replay or restore')
            require(a['caps'][n]['outputs']['live'][0]==a['caps']['16']['outputs']['live'][0]
                    and b['ask']['caps'][n]['vm'][0]==b['ask']['caps']['16']['vm'][0],'frozen graph')
        for s in (a['transfer'],b['rank']['reuse'],b['ask']['reuse']):
            require(s['cost']==80 and s['outputs']['intact']==s['outputs']['restore'],'transfer')
    for f,h in json.loads((BASE/'stopped.json').read_text()).items():
        block=[r for r in late if r['group']==int(f[4:6])]
        require(digest(b''.join(canonical(r)+b'\n' for r in block))==h,'resume')
    scores,changes,delta={},{},{}
    def add(tag,table,live,pairs=()):
        require(len(table)==16 and all(set(row)==set(table[0]) for row in table),'membership')
        require(all(type(x) is int and 0<=x<=128 for r in table for x in r.values()),'raw')
        scores[tag]={name:sum(r[name] for r in table) for name in table[0]}
        for a,b in [(live,n) for n in table[0] if n not in (live,'identity','restore')]+list(pairs):
            delta[tag+'/'+a+'-'+b]=paired(table,a,b)
    for k in KINDS:
        rows=[(r,s) for r,s in zip(base,fix) if r['kind']==k]
        for i,n in enumerate(('16','32')):
            p=[('sham','cut'),('cut','library'),('cut','best')]
            add(k+'/original/'+n,[a['caps'][n]['score'] for a,b in rows],'live',p)
            add(k+'/rank/'+n,[dict(b['rank'][n]['score'],original=a['caps'][n]['score']['live'],
                    best=a['caps'][n]['score']['best']) for a,b in rows],'learned')
            add(k+'/goal/'+n,[b['ask']['caps'][n]['score'] for a,b in rows],'live',p)
            add(k+'/buyer/'+n,[dict(live=a['caps'][n]['score']['live'],
                    **{mode:x['score'][i] for mode,x in a['own'].items()}) for a,b in rows],'live')
        add(k+'/acquisition',[dict(goal=b['ask']['caps']['16']['score']['live'],
                old=b['rank']['16']['score']['learned'],information=b['ask']['other']) for a,b in rows],'goal')
        for arm in ('original','rank','goal'):
            add(k+'/'+arm+'/reuse',[(a['transfer'] if arm=='original' else
                b['rank' if arm=='rank' else 'ask']['reuse'])['score'] for a,b in rows],
                'intact',[('empty','misleading')])
        if k not in STRUCTURE:
            continue
        x=[r for r in late if r['kind']==k]
        y=[r for r in post if r['kind']==k]
        add(k+'/binding',[r['recipient']['score'] for r in x],'full')
        for arm,cohort in [('late',x),('postlate',y)]:
            table=[dict(r['score'],medoid=t['score']['best']) for r,t in zip(cohort,x)]
            add(k+'/'+arm,table,'late')
            changes[k+'/'+arm]={c:sum(r['trees']['late']!=r['trees'][c] for r in cohort)
                                for c in ('suppress','mutation','old','neutral')}
        changes[k]=dict(first_after_24=sum(r['first'] is not None for r in x),
                        ambiguous_recipient=sum(r['recipient']['witness'] is not None for r in x),
                        single_at_32=sum(b['ask']['snaps']['32'][1]==1 for a,b in rows),
                        solved_at_16=sum(b['ask']['caps']['16']['score']['live']==128 for a,b in rows))
    ix=np.random.default_rng(734119).integers(0,8,(20000,8))
    effects={}
    for label,x in delta.items():
        mu,lo,hi=interval(x,len(delta))
        desc=np.quantile(x[ix].mean(1),[.025,.975]) if np.ptp(x)>0 else []
        effects[label]=dict(points=100*mu,paired95=[100*v for v in desc],
                            simultaneous95=[100*lo,100*hi])
    # Two registered panels of 2 * ((12+4)+(13+4)) structural contrasts,
    # 2 * (12+13) control contrasts and 2 * 4 reuse contrasts per panel.
    log=math.log(4*248/.05)
    power=dict(contrasts=248,zero_harm_min=math.floor(-log/math.log(.98))+1,
               zero_sham_min=math.floor(-log/math.log(.99))+1,
               ten_points_min=math.floor(2*log/.1**2)+1)
    def bills(rows,names):
        return {k:sum(r[k] for r in rows) for k in names}
    costs=dict(practice=bills([r['cost'] for r in training],('cpu','training_words','proposed_words')),
        priors=bills(priors,('cpu','tested')),study=bills(base,('total_cpu','child_cpu','wall','charge')),
        peak_study_kib=max(r['peak'] for r in base),
        rank=bills([b['rank'] for b in fix],('process','child','wall')),
        goal=bills([b['ask'] for b in fix],('process','child','wall','units')),
        late=bills(late,('cpu','child','wall')),postlate=bills(post,('cpu','child')),
        goal_work={k:sum(b['ask']['cost'][k] for b in fix) for k in fix[0]['ask']['cost']})
    return dict(totals_of_2048=scores,effects=effects,diagnostics=changes,bill=costs,
                power=power,blocks=8,contrasts=len(delta))


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,allow_nan=False))
