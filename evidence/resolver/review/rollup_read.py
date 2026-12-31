"""Read every resolver report column including the distinct random selectors."""
from collections import Counter
from functools import lru_cache
from itertools import product
import json
from math import comb,log,sqrt
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import terms_read as t,geometry_read as u
else:
    import terms_read as t,geometry_read as u
m=t.m
check=m.check
BUYERS=(*m.MAIN,'challenge')
HERE=Path(__file__).parent


@lru_cache(None)
def joint(u,v):
    # Count future words on complete product states, including actual
    # binary flag values. Format permutations reduce the number of pairs.
    states={(-1,0,-1,0):1}
    transitions={}
    total=0
    for n in range(1,19):
        after=Counter()
        for state,count in states.items():
            if state not in transitions:
                a,b,c,d=state
                transitions[state]=Counter(t.step(u,a,b,i)+t.step(v,c,d,i) for i in range(20))
            for target,mult in transitions[state].items():
                after[target]+=count*mult
        states=after
        check(sum(after.values())==20**n,'count')
        if n>=12:
            total+=sum(c for (_,i,_,j),c in after.items() if i==j==1)*20**(18-n)
    return total/(7*20**18)


@lru_cache(None)
def table(classes):
    n=len(classes)
    kernel=np.empty((1+120*n,1+120*n))
    sizes=np.array([i.bit_count() for i in range(1024)])
    labels=np.array(t.PREDICATES)
    k=sizes[labels[:,None]&labels]
    kernel[0,0]=joint(t.START,t.START)
    for i,r in enumerate(classes):
        a=slice(1+120*i,121+120*i)
        kernel[0,a]=kernel[a,0]=joint(t.START,(r,7))
        for j,s in enumerate(classes[:i+1]):
            block=slice(1+120*j,121+120*j)
            vals=np.array([joint((r,7),(s,7<<(3-z))) for z in range(4)])
            kernel[a,block]=kernel[block,a]=vals[k]
    return kernel


def name(engine,arm):
    return 'random_pair' if (engine,arm)==('learned','random') else arm


def metric(records):
    q=np.array([[v['credit'] for v in seq] for seq in records])
    h=np.array([[v['hits'] if v['eligible'] else 0 for v in seq] for seq in records])
    crossing=np.where(h[:,0,None]>=104,16,np.where(h[:,1:]>=104,32,0))
    out=dict(hits=h.sum(0).tolist(),credits=q.tolist(),correct=h.tolist(),
             cluster=q.reshape(2,4,3).mean(0).tolist(),
             forfeits=sum(not r['eligible'] for seq in records for r in seq))
    for i,key in enumerate(('freeze','reopen')):
        path=crossing[:,i].tolist()
        out[key]=dict(first=[n or None for n in path],censored=path.count(0),
                      capped=sum(n or 32 for n in path)/8)
    return out,q.mean(0)


def diagnosis(data,classes,search,candidate,models):
    projected=search['bill']['projection']
    k=table(classes)
    mu=np.array(search['bill']['marginal'])
    axes=np.r_[0,1+120*classes.index(9)+np.arange(120),1+120*classes.index(25)+np.arange(120)]
    conventional,transfer,prior=u.geometry()
    check(np.max(abs(k[np.ix_(axes,axes)]-prior))<1e-14,'common geometry')
    norm=mu@prior@mu
    h=(k[:,axes]@mu)
    def risk(gram,h,ids):
        return sum(sum(gram[i,j] for j in ids)-12*h[i] for i in ids)/36+norm
    err={}
    for arm,q in models['bill']['choices'].items():
        err[name('learned',arm)]=risk(k,h,q['steps'])
    ordinary=transfer@mu
    for arm,p in (search['models']|candidate['models']).items():
        check(arm not in err,'duplicate')
        err[arm]=risk(conventional,ordinary,u.ids(p))
    check(set(data['excess'])==set(err) and 'random' in err and 'random_pair' in err,'columns')
    peak=max(abs(data['excess'][k]-v) for k,v in err.items())
    check(peak<1e-11 and data['variance']==projected['variance'] and
          abs(data['variance']-candidate['bill']['ideal_mse'])<1e-11,'risk')
    check(data['active']==len(models['bill']['active']) and
          data['same_restart']==(models['models']['live']['raw']==models['models']['fresh']['raw']),
          'diagnostics')
    return float(peak),abs(err['random']-err['random_pair'])>1e-11


def audit(folder):
    raw=(folder/'result.json').read_bytes()
    result=json.loads(raw)
    classes=tuple(q[0] for q in json.loads((folder/'learning.json').read_bytes())['catalog']['classes'])
    checks={}
    for filename in ('readback','readback_extra'):
        checks.update(json.loads((HERE/(filename+'.json')).read_bytes())['methods'])
    for filename in ('terms_read','terms_fixed'):
        for buyer,z in json.loads((HERE/(filename+'.json')).read_bytes())['buyers'].items():
            checks['learned-'+buyer]=z
    files={}
    tags=set()
    def load(q,b):
        path=folder/f'{q}-{b}.json.gz'
        files[path.name]=m.sha(path.read_bytes())
        return m.archive(folder,q,b)
    peak=0.
    metrics=0
    distinct=0
    comparisons={}
    for buyer in BUYERS:
        tape,oracle=load('tapes',buyer),load('grade-oracle',buyer)
        bills=dict(actions=sum(m.actions(z['data']['x'])['actions'] for z in tape),
              buy=m.timing(tape),oracle=m.timing(oracle))
        fits={}
        rows={}
        for method in ('learned','search','challenge'):
            fit=load(method,buyer)
            fits[method]=fit
            results=load('grade-'+method,buyer)
            check(checks[method+'-'+buyer]['archives']==list(map(m.sha,(tape,fit,results))),'raw')
            bills[method]=dict(grade=m.timing(results),
                       fit=m.timing([p for row in fit for p in row['caps'].values()]))
            for arm in results[0]['caps']['16']:
                key=name(method,arm)
                tag=buyer+'-'+key
                check(tag not in tags,'collision')
                tags.add(tag)
                rows[key]={}
                for law in m.LAWS:
                    raw_scores=[[z['caps'][q][arm] for q in m.STAGES] for z in results if z['k']==law]
                    summary,q=metric(raw_scores)
                    record=result['table'][tag][law]
                    u.close(record['q'],q)
                    check({a:z for a,z in record.items() if a!='q'}==summary,'score table')
                    rows[key][law]=q
                    metrics+=1
        check(bills==result['bills'][buyer],'clocks')
        for law in m.LAWS:
            visible=result['live_points'][buyer][law]
            check(set(visible)==set(rows)|{'frozen_against_cold'} and
                  set(visible['frozen_against_cold'])==set(rows),'point labels')
            live=rows['live'][law]
            for arm,key in rows.items():
                u.close(visible[arm],100*(live-key[law]))
                u.close(visible['frozen_against_cold'][arm],100*(live[1]-key[law][2]))
        for i,row in enumerate(tape):
            k=row['k']
            rec=result['diagnosis'][buyer][k][i//5]
            models=fits['learned'][i]
            check((row['g'],models['h'])==(rec['g'],rec['h']),'group')
            events=models['caps']['32']['bill']['events']
            for j,tag in enumerate(('live','early','initial','shuffle')):
                trial=np.array([(z['receipt']-z['prob'][j])**2 for z in events])
                u.close(rec['brier'][tag],[trial[1:16].mean(),trial[16:].mean()])
            for n in ('16','32'):
                error,differ=diagnosis(rec[n],classes,*(fits[method][i]['caps'][n]
                       for method in ('search','challenge','learned')))
                peak=max(peak,error)
                distinct+=int(differ)
        comparisons[buyer]={k:{q:rows[q][k][[0,2]].tolist() for q in
          ('live','challenge','project','same_initial','same_shuffle','all_initial','random_pair','random')}
          for k in m.LAWS[3:]}
    n=len(tags)
    contrasts=len(m.LAWS)*(comb(n,2)+comb(n*2,2))
    radius=sqrt(log(40*contrasts)/2)
    check(set(result['table'])==tags and result['methods']==n and result['sources']==files and
          (result['contrasts'],result['clusters'],result['radius'])==(contrasts,4,radius),'family')
    return dict(report=m.sha(raw),methods=n,files=len(files),cells=metrics,comparisons=contrasts,
          radius=radius,peak_error=peak,different_random_risk=distinct,quality=comparisons)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('resolver')
    print(m.canonical(audit(folder)).decode())
