"""Descriptive endpoints over eight entire groups. No confirmation status."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from interlock.gate import interval
from work.route import require,digest,canonical


def read(name):
    return [json.loads(x) for x in (Path(__file__).parent/(name+'.jsonl')).read_bytes().splitlines()]


def summarize():
    kinds=('return','spend','keep','flip')
    files=['rows','extended','reuse','safety','profiles','optimal']
    data={name:read(name) for name in files}
    for r in data.values():
        require([(q['group'],q['kind']) for q in r]==list(product(range(20,28),kinds)),'membership')
    tables,delta,learning={},{},{}
    def score(label,table,main,extra=()):
        require(len(table)==8 and all(set(x)==set(table[0]) for x in table),'rows')
        require(all(type(v) is int and 0<=v<=128 for r in table for v in r.values()),'score')
        tables[label]={k:sum(x[k] for x in table) for k in table[0]}
        for a,b in [(main,k) for k in table[0] if k not in (main,'identity','restore')]+list(extra):
            delta[label+'/'+a+'-'+b]=np.array([(x[a]-x[b])/128 for x in table])
    for k in kinds:
        block=[tuple(v[i] for v in data.values()) for i in range(kinds.index(k),32,4)]
        for a,e,r,s,p,o in block:
            require(a['original']==a['replay']==digest(canonical([a['rows'],a['pre']])),'trace')
            require(e['early']==e['audit'] and a['charge']==448,'audit')
            for n in ('16','32'):
                for z,main in ((a,'live'),(e,'expanded')):
                    v=z['caps'][n]['outputs']
                    require(v[main]==v['identity']==v['restore'] and v[main][1:3]==v['sham'][1:3],'restore')
                    require(v[main][0]==z['caps']['16']['outputs'][main][0],'freeze')
                    require(all(128-(raw[2]^z['caps'][n]['gold']).bit_count()==z['caps'][n]['score'][name]
                                for name,raw in v.items()),'packed grade')
        for n in ('16','32'):
            first,second=[],[]
            for a,e,r,s,p,o in block:
                c=a['caps'][n]['score']
                z=o['arms']['shared'][n]['score']
                first.append(dict(c,posterior=z[n],posteriorFrozen=z['16']))
                second.append(dict(e['caps'][n]['score'],first=c['live'],posterior=z[n],posteriorFrozen=z['16'],
                                   fixed=c['strong'],fresh=c.get('strong32',c['strong'])))
            score(k+'/first/'+n,first,'live',[('sham','cut'),('cut','start')])
            score(k+'/edit/'+n,second,'expanded',[('sham','cut'),('utility','fixed_utility')])
        score(k+'/buyer',[dict(shared=a['caps']['16']['score']['live'],
              **{m:r['score']['learner'] for m,r in a['other'].items()}) for a,*_ in block],'shared')
        for label in (['related','independent'] if k in kinds[:2] else ['independent']):
            score(k+'/'+label,[r[label]['score'] for a,e,r,s,p,o in block],
                   'intact',[('empty','misleading')])
        score(k+'/edited_donation',[e['reuse']['score'] for a,e,r,s,p,o in block],
              'intact',[('empty','misleading')])
        for model in ('first','edited'):
            score(k+'/shift/'+model,[dict({name[len(model)+1:]:v for name,v in s['score'].items()
               if name.startswith(model+'_')},privileged=s['score']['privileged'])
               for a,e,r,s,p,o in block],'intact',[('empty','misleading')])
        learning[k]={}
        for n in ('0','100','1000','10000'):
            rows=[p['profile'][n] for a,e,r,s,p,o in block]
            q=np.array([p['correct'] for p in rows])
            learning[k][n]=dict(correct=q.sum(0).tolist(),change=(q-q[:,0,None]).sum(0).tolist(),
                    first=[p['first_perfect'] for p in rows],censored=sum(p['first_perfect'] is None for p in rows),
                    capped_charge=sum(p['cap_charged'] for p in rows))
    ix=np.random.default_rng(194783).integers(0,8,(20000,8))
    effects={}
    for label,x in delta.items():
        mu,lo,hi=interval(x,len(delta))
        ci=np.quantile(x[ix].mean(1),[.025,.975]) if np.ptp(x)>0 else []
        effects[label]=dict(points=100*mu,paired95=[100*v for v in ci],simultaneous95=[100*lo,100*hi])
    billing={}
    def bill(name,rows,keys):
        billing[name]={k:sum(r[k] for r in rows) for k in keys}
    bill('practice',[r for r in read('practice') if r['n']==10000],('tests','price','cpu'))
    bill('utility',read('utility'),('bench','mixed','charge','candidate_jobs','cpu'))
    bill('screen',read('screen'),('price','cpu'))
    for name,rows in data.items():
        bill(name,rows,[k for k in ('cpu','child','wall','bind','refit','charge') if k in rows[0]])
    billing['peak_parent_kib']=max(r['peak'] for r in data['rows'])
    expected={}
    for n in ('16','32'):
        z=[r['arms']['shared'][n]['expected'] for r in data['optimal'] if r['kind']=='return']
        expected[n]={k:sum(r[k] for r in z)/8 for k in z[0]}
    return dict(contrasts=len(delta),groups=8,counts_of_1024=tables,bill=billing,
                commissioning=8,additional=[0,1,2,4,8,16,24],curves=learning,effects=effects,
                return_expectation=expected)


if __name__=='__main__':
    print(json.dumps(summarize(),sort_keys=True,allow_nan=False))
