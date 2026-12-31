"""Paired comparisons for reopening, repeated requests, transfer and acquisition."""
from .records import (FIRST,RULES,canonical,digest,read,total,require,pack,path,commit_once)
from .results import compare,mean,FAMILY,check


def evaluate():
    service=read('service')
    late=read('late',FIRST+2000)
    source=read('reuse',FIRST+1000)
    union=read('isolate',FIRST+1000)
    study=read('question',FIRST+1000)
    intervals={}
    names={}
    tables={}
    failed=[]
    counts={}
    buyers=[]
    costs=[]
    scores=[]
    cases={}
    def insert(key,g,k,m,r):
        u=cases.setdefault(key+'/'+k,{}).setdefault(m,{})
        require(g not in u and r['q']==(r['hits']/2048 if r['ok']else 0.),'unit')
        u[g]=r['q']
        if not r['ok']:
            failed.append([key,g,k,m])
        counts[key]=counts.get(key,0)+1
    for (g,k),v in service.items():
        for m,row in v['arms'].items():
            for n,r in row.items():
                insert('service/'+n,g,k,m,r['score'])
    for (g,k),v in late.items():
        for n,row in v['rows'].items():
            for m,r in row.items():
                insert('late/'+n,g,k,m,r['marks'])
    for (g,k),v in source.items():
        for case,r in v['cases'].items():
            key='transfer/'+case
            for m,w in r['arms'].items():
                insert(key,g,k,m,w['mark'])
            insert(key,g,k,'union',union[g,k]['cases'][case]['mark'])
            u=study[g,k]['cases'][case]
            b=u['buy']
            require(u['goals']==r['goals']and study[g,k]['sender']==v['sender'],'world')
            buyers.append(b['cost'])
            for tag,a in u['programs'].items():
                tape=b['tapes'][tag]
                require(tape['x'][:15]==r['purchase']['x'][:15] and
                        tape['y'][:15]==r['purchase']['y'][:15] and
                        tape['sha']==digest(canonical([tape['x'],tape['y']])),'observations')
                costs.append(a['make'])
                for m,result in a['arms'].items():
                    mark=result['score']
                    price=check(tape,result['body'],mark,16)
                    costs.extend((result['price'],result['vote'],mark['fee']))
                    scores.append(price)
                    if m=='cold':
                        insert('buyer/'+case,g,k,tag,mark)
                    if tag=='learned':
                        insert('weights/'+case,g,k,m,mark)
                        if m in ('intact','wrong','shuffled'):
                            insert(key,g,k,'joint-'+m,mark)
    for key,methods in cases.items():
        tab=tables[key]={}
        ref=dict(service='carry',late='reopen',transfer='joint-intact',
                 buyer='learned',weights='intact')[key.split('/')[0]]
        names[key]=ref
        for m,d in methods.items():
            q=[d[g]for g in sorted(d)]
            require(d.keys()==methods[ref].keys(),'pair')
            tab[m]=dict(mean=mean(q),scores=q,solved=sum(v>=.9 for v in q))
        for m,v in tab.items():
            if m!=ref:
                intervals[key+'/'+ref+'/'+m]=compare(tab[ref]['scores'],v['scores'])
        if key.startswith('transfer/'):
            for m in ('empty','guard','intact','wrong','union'):
                for n in ('empty','wrong'):
                    if m!=n:
                        intervals[key+'/'+m+'/'+n]=compare(tab[m]['scores'],tab[n]['scores'])
    elapsed={}
    for m in next(iter(service.values()))['arms']:
        a=[v['arms'][m]for v in service.values()]
        elapsed[m]=dict(total=total(*(r['32']['cumulative']for r in a)),
                        bytes=sum(u['work']['bytes']for r in a for u in r.values()),
                        uses=sum(u['work']['action']=='reuse'for r in a for u in r.values()))
    for k in RULES:
        for m in elapsed:
            if m in ('carry','final'):
                continue
            times=[r['arms'] for (g,q),r in service.items()if q==k]
            passed=[float(u['carry']['32']['cumulative']['cpu']<=
                          .8*u[m]['32']['cumulative']['cpu'])for u in times]
            intervals['cpu/'+k+'/'+m]=compare(passed,[.5]*8)
    require(3725+1575+len(intervals)<=FAMILY and all(v['lower']<=0<=v['upper']
             for v in intervals.values()),'power')
    return dict(tables=tables,counts=counts,failed=failed,reference=names,service=elapsed,
                decisions=total(*buyers),new_work=total(*costs),endpoint_count=len(scores),
                largest=max(v['cpu']for v in scores),grades=sum(counts.values()),
                comparisons=len(intervals)),intervals


if __name__=='__main__':
    r,i=evaluate()
    commit_once(path('follow'),pack(r))
    commit_once(path('follow-intervals'),pack(i))
    print(r['endpoint_count'],r['comparisons'],len(r['failed']),r['decisions'],r['new_work'])
    for key,tab in r['tables'].items():
        if key.split('/')[0]in ('buyer','weights')and key.split('/')[-1] in RULES[-2:]:
            print(key,*(f"{m}={v['mean']:.4f}"for m,v in tab.items()))
