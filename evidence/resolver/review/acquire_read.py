"""Additional acquisition paths, treatment contrasts and joined deployment receipts."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
from math import comb,log,sqrt
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import rollup_read as r,order_read as o
else:
    import rollup_read as r,order_read as o
m,t,u,b=r.m,r.t,r.u,r.u.b
check=m.check
ARMS=('earned','neutral','scrambled')
REPORT='acquisition.json'
HERE=Path(__file__).parent


@lru_cache(64)
def candidates(n,terms):
    menu=b.menu(n)[0]
    rules,masks=np.asarray(terms,dtype=np.int32).T
    keys=np.full((len(menu),len(terms)),-1,dtype=np.int32)
    votes=np.zeros(keys.shape)
    for column in zip(*(w+[20]*(8-len(w)) for w in menu)):
        token=np.array(column,dtype=np.int32)[:,None]
        k=token>>1
        gate=np.where(keys<0,1,np.where(keys==k,2,4)).astype(np.int32)
        ok=masks&(1<<k)!=0
        votes=np.where(ok&((rules&(8*gate))>0),token&1,votes)
        keys=np.where(ok&((rules&gate)>0),k,keys)
    return m.sha(menu),m.sha(votes.tobytes()),menu,votes.astype(int)


def check_path(row,learned,arm,training,goals):
    x,y=m.history(row,arm)
    terms=t.codebook(training)
    h=(row['g']-m.GROUPS.start)%4
    p=t.weights(training,h)[[0,2,3]].tolist()
    observations=learned['caps']['32']['bill']['events']
    d=row['data']
    events=d['events']
    check(len(events)==32 and events[0]==dict(n=0,orient=True,forecast=.5),'opener')
    bits=np.ones(len(terms)-1,np.uint32)
    plain=1
    largest=0.
    choices=[]
    actual=ARMS.index(arm)
    scores=[]
    for i in range(1,32):
        event=events[i]
        code,vote,qs,flag=candidates(i,terms)
        check((event['n'],event['menu'],event['voting'],event['prior'])==
             (i,code,vote,m.sha(bits.tobytes())),'input hashes')
        gains=np.array(event['gain'])
        values=np.array(event['forecast'])
        check(gains.shape==values.shape==(3,256) and np.isfinite(gains).all() and gains.min()>=0 and
              np.isfinite(values).all() and values.min()>-1e-12 and values.max()<1+1e-12,'menu')
        rankings=[sorted(range(256),key=lambda j:-a[j])[:2] for a in np.round(gains,12)]
        w=event['index']
        check(rankings==event['choice'] and rankings[actual][0]==w and x[i]==qs[w],'winner')
        choices.append([qs[j] for j,_ in rankings])
        # On this exact history the independent deployment likelihood stream
        # must imply the same pre-response prediction in display orientation.
        before=np.array(observations[i-1]['evidence'])[[0,2,3]]
        after=np.array(observations[i]['evidence'])[[0,2,3]]
        normalized=after/before
        observed=values[:,w]
        delta=max(abs((observed if y[i] else 1-observed)-normalized))
        largest=max(float(max(abs(before-event['evidence']))),float(delta),largest)
        scores.append((observed-y[i])**2)
        matches=flag[w]==(y[i]^y[0])
        bits|=matches[1:].astype(np.uint32)<<i
        plain*=int(matches[0])
    check(largest<1e-11,'chosen forecast')
    complete=31*256
    work=dict(tag=arm,arms=list(ARMS),prior=p,horizon=m.sha(goals),readings=32,proposals=complete,
         ranked=3*complete,evaluations=(complete+128)*len(terms),cross=complete*128*25,
         triples=31*comb(122,3)*12,final=m.sha(bits.tobytes()),plain=plain,
         repeats=32-len(set(map(tuple,x))))
    check(work==d['work'],'charges')
    return dict(error=largest,choices=choices,brier=np.array(scores),work=work)



def compact(folder,arm,rows):
    path=folder/f'compact-{arm}.json.gz'
    raw=path.read_bytes()
    records=json.loads(m.gzip.decompress(raw))
    check(records['source']==m.sha((folder/f'tapes-{arm}.json.gz').read_bytes()),'full digest')
    for thin,row in zip(records['cases'],rows,strict=True):
        d=thin['data']
        large=row['data']
        check(d['sha']==m.sha(large) and dict(row,data=d)==thin,'transaction')
        check({key:large[key] for key in ('x','y','work')}=={key:d[key] for key in ('x','y','work')},
               'purchases')
        check(d['events'][0]==large['events'][0],'opening')
        for e,o in zip(d['events'][1:],large['events'][1:],strict=True):
            check(e['sha']==m.sha(o),'event')
            fields={k:v for k,v in o.items() if k not in ('gain','forecast')}
            check(fields=={k:e[k] for k in fields},'prefix')
            for key in ('gain','forecast'):
                for i,(top,runner) in enumerate(o['choice']):
                    numbers=o[key][i]
                    check(e[key][i]==numbers[o['index']] and
                          e[key+'_top'][i]==[numbers[top],numbers[runner]],'selected projections')
    return m.sha(raw)

def dialogue(folder):
    training=json.loads((folder/'learning.json').read_bytes())
    rng=m.Random(6810517)
    proxy=[[rng.randrange(20) for _ in range(12+rng.randrange(7))] for _ in range(128)]
    for g in m.GROUPS:
        check(not set(map(tuple,proxy))&set(map(tuple,m.goals(g))),'held words')
    traces={}
    responses={}
    info={}
    for arm in ARMS:
        rows=m.archive(folder,'tapes',arm)
        models=m.archive(folder,'learned',arm)
        traces[arm]=rows
        purchase=Counter()
        burden=Counter()
        errors=[]
        ms=[]
        decisions=[]
        for row,model in zip(rows,models,strict=True):
            q=check_path(row,model,arm,training,proxy)
            errors.append(q['error'])
            ms.append(q['brier'])
            decisions.append(q['choices'])
            burden.update({k:v for k,v in q['work'].items() if type(v) is int and k!='plain'})
            purchase.update(m.actions(row['data']['x']))
        responses[arm]=decisions
        contrasts={}
        for i,j in combinations(range(3),2):
            counts=[]
            for choices in decisions:
                mismatch=[int(a[i]!=a[j]) for a in choices]
                counts.append([sum(mismatch[:15]),sum(mismatch[15:])])
            contrasts[ARMS[i]+'-'+ARMS[j]]=counts
        metrics=np.array(ms).reshape(8,5,31,3)
        by_law={key:[metrics[:,i,a:b].mean((0,1)).tolist() for a,b in ((0,15),(15,31))]
                for i,key in enumerate(m.LAWS)}
        info[arm]=dict(inputs=[m.sha(rows),m.sha(models)],compact=compact(folder,arm,rows),
                       cost=purchase,work=burden,
                       local_disagreements=contrasts,chosen_mse=by_law,max_error=max(errors))
    first={}
    for left,right in combinations(ARMS,2):
        same=[]
        for i,(x,y) in enumerate(zip(traces[left],traces[right],strict=True)):
            a,b_=x['data'],y['data']
            n=next((j for j in range(1,32) if a['x'][j]!=b_['x'][j]),32)
            check(a['y'][:n]==b_['y'][:n],'paired replies')
            q=responses[left][i]
            q2=responses[right][i]
            check(q[:n]==q2[:n] and all(q[j][ARMS.index(left)]==q[j][ARMS.index(right)]
                   for j in range(n-1)),'paired actions')
            same.append(n+1 if n<32 else None)
        first[left+'-'+right]=same
    return dict(proxy=m.sha(proxy),buyers=info,first=first)


def replay(folder):
    source=m.archive(folder,'tapes','earned')
    records=m.archive(folder,'replay','earned')
    for original,r in zip(source,records,strict=True):
        check(r['sha']==m.sha(original['data']) and r['requests']==32,'replay receipt')
        m.allowed(r['cost'],float('inf'))
    return dict(raw=m.sha(records),cost=m.timing(records),requests=1280)


def deploy(folder,arm,lib):
    check(arm in ARMS,'buyer')
    initial=m.main(folder,[method+'-'+arm for method in ('search','challenge')])
    conventional=u.study(folder,lib,arm)
    return dict(initial=initial,conventional=conventional,
                pairs=o.check_projection(folder,lib,arm))


def load_receipts():
    learned=json.loads((HERE/'terms_active.json').read_bytes())['buyers']
    return {q:dict(json.loads((HERE/('extra_'+q+'.json')).read_bytes()),updated=learned[q]) for q in ARMS}


def aggregate(folder):
    raw=(folder/REPORT).read_bytes()
    result=json.loads(raw)
    prior=json.loads((folder/'result.json').read_bytes())
    for field in ('sources','table','bills','diagnosis','live_points'):
        check(all(result[field][k]==z for k,z in prior[field].items()),'existing '+field)
    archive=dict(prior['sources'])
    tags=set(prior['table'])
    def load(q,arm):
        path=folder/f'{q}-{arm}.json.gz'
        archive[path.name]=m.sha(path.read_bytes())
        return m.archive(folder,q,arm)
    classes=tuple(q[0] for q in json.loads((folder/'learning.json').read_bytes())['catalog']['classes'])
    peak=0.
    summary={}
    for arm,receipt in load_receipts().items():
        original=receipt['initial']
        history=load('tapes',arm)
        oracle=load('grade-oracle',arm)
        event=original['oracles'][arm]
        check(event['archives']==list(map(m.sha,(history,oracle))),'purchases')
        bills=dict(actions=event['actions']['32']['actions'],oracle=event['judge'],buy=event['purchase'])
        fits={}
        rows={}
        for method in ('learned','challenge','search'):
            f=load(method,arm)
            fits[method]=f
            graded=load('grade-'+method,arm)
            source=(receipt['updated'] if method=='learned' else original['methods'][method+'-'+arm])
            check(source['archives']==list(map(m.sha,(history,f,graded))),'case membership')
            bills[method]=dict(fit=m.timing([q for v in f for q in v['caps'].values()]),
                              grade=m.timing(graded))
            for key in graded[0]['caps']['16']:
                name=r.name(method,key)
                tag=arm+'-'+name
                check(tag not in tags,'duplicate')
                tags.add(tag)
                rows[name]={}
                for k in m.LAWS:
                    scores=[[a['caps'][stage][key] for stage in m.STAGES] for a in graded if a['k']==k]
                    derived,q=r.metric(scores)
                    saved=result['table'][tag][k]
                    check(derived=={x:y for x,y in saved.items() if x!='q'},'score')
                    u.close(saved['q'],q)
                    rows[name][k]=q
        check(bills==result['bills'][arm],'bills')
        for k in m.LAWS:
            points=result['live_points'][arm][k]
            check(set(points)==set(rows)|{'frozen_against_cold'} and
                  set(points['frozen_against_cold'])==set(rows),'labels')
            z=rows['live'][k]
            for name,v in rows.items():
                u.close(points[name],100*(z-v[k]))
                u.close(points['frozen_against_cold'][name],100*(z[1]-v[k][2]))
        for i,model in enumerate(fits['learned']):
            d=result['diagnosis'][arm][model['k']][i//5]
            check((d['h'],d['g'])==(model['h'],model['g']),'pairing')
            events=model['caps']['32']['bill']['events']
            for j,name in enumerate(('live','early','initial','shuffle')):
                loss=np.array([(e['receipt']-e['prob'][j])**2 for e in events])
                u.close(d['brier'][name],[loss[1:16].mean(),loss[16:].mean()])
            for n in ('16','32'):
                error,_=r.diagnosis(d[n],classes,*(fits[meth][i]['caps'][n]
                                           for meth in ('search','challenge','learned')))
                peak=max(peak,error)
        summary[arm]={k:{name:rows[name][k][[0,2]].tolist() for name in
            ('live','initial','same_initial','shuffle','challenge','project')} for k in m.LAWS[3:]}
    n=len(tags)
    comparisons=5*(comb(n,2)+comb(2*n,2))
    radius=sqrt(log(40*comparisons)/2)
    check(result['sources']==archive and set(result['table'])==tags,'union')
    check((n,comparisons,4,radius)==tuple(result[k] for k in
          ('methods','contrasts','clusters','radius')),'comparison units')
    return dict(raw=m.sha(raw),sources=len(archive),methods=n,contrasts=comparisons,radius=radius,
              summary=summary,diagnostic_error=peak)


if __name__=='__main__':
    path=Path(sys.argv[2]) if len(sys.argv)>2 else Path('resolver')
    mode=sys.argv[1]
    if mode in ARMS:
        m.archive=lru_cache(None)(m.archive)
    value=(deploy(path,mode,b.library(sys.argv[3])) if mode in ARMS else
          {'dialogue':dialogue,'replay':replay,'aggregate':aggregate}[mode](path))
    print(m.canonical(value).decode())
