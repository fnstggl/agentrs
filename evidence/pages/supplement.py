"""Paired estimates for the conventional interventions and recipient diagnostics."""
from collections import defaultdict
from .records import (read,RULES,FIRST,units,canonical,digest,total,require,eligible,
                      path,commit_once,pack)
from .results import mean,compare,FAMILY
from .service import STEPS,MODES


def collect():
    cuts,service=read('cuts'),read('service')
    reuse=read('reuse',FIRST+1000)
    late=read('late',FIRST+2000)
    focused=read('focused',FIRST+3000)
    costs=defaultdict(list)
    q=defaultdict(list)
    detail={}
    failed=count=0
    for g,k in units():
        def keep(tag,a,r):
            nonlocal failed,count
            require(r['artifact']==a['body']['sha']==digest(a['body']['raw'].encode()),'artifact')
            require(r['q']==(r['hits']/5888 if r['ok']else 0.) and r['hits']==sum(r['strata']),'score')
            fee=total(a['charge'],r['fee'])
            require(not r['ok'] or eligible(fee),'cost')
            costs[tag].append(fee)
            costs[tag+'/execution'].append(r['execution'])
            q[k+'/'+tag].append(r['q'])
            count+=1
            failed+=int(not r['ok'])
        for m,a in cuts[g,k]['arms'].items():
            for n,r in a['scores'].items():
                keep('cuts/'+m+'/'+n,a,r)
        v=service[g,k]
        costs['service/buy'].append(v['buy'])
        for m,arms in v['arms'].items():
            for n,a in arms.items():
                keep('service/'+m+'/'+n,a,a['score'])
        for stage,v in (('late',late[g+2000,k]),('focused',focused[g+3000,k])):
            for m,a in v['arms'].items():
                require(a['work']['input']==a['score']['prefix']==v['tapes'][a['source']]['sha'],'late input')
                keep(stage+'/'+m,a,a['score'])
            costs[stage+'/mutation'].append(v['mutation']['charge'])
            for t in v['tapes'].values():
                costs[stage+'/buy'].append(t['cost'])
        v=reuse[g+1000,k]
        for m,a in v['arms'].items():
            keep('reuse/'+m,a,a['score'])
        costs['reuse/buy'].append(v['tape']['cost'])
        for m in ('buy','fit','head','strip'):
            costs['reuse/source/'+m].append(v['source'][m])
    comparisons={}
    for k in RULES:
        def pair(a,b):
            comparisons[k+'/'+a+'_'+b]=compare(q[k+'/'+a],q[k+'/'+b])
        for n in ('16','32'):
            for m in ('removed','sham','restored'):
                pair('cuts/original/'+n,'cuts/'+m+'/'+n)
            pair('cuts/sham/'+n,'cuts/removed/'+n)
        for m in ('frozen','start','fresh','repeat','truncate','neutral','rival'):
            for stage in ('late','focused'):
                pair(stage+'/reopen',stage+'/'+m)
        for m in ('absent','deleted','wrong','restored','misleading','guard'):
            pair('reuse/intact','reuse/'+m)
        for m in ('guard','guard-misleading','misleading'):
            pair('reuse/absent','reuse/'+m)
        for n in STEPS:
            for m in MODES:
                if m!='increment' and (m!='final' or n==32):
                    pair('service/increment/'+str(n),'service/'+m+'/'+str(n))
        for label,s in (('late',late),('focused',focused)):
            details=[r for (g,h),r in s.items()if h==k and r['late']]
            if details:
                detail[label+'/'+k]={m:[r['arms'][m]['score']['q']for r in details]for m in details[0]['arms']}
    require(len(comparisons)+5000<=FAMILY,'allocation')
    return dict(grades=count,failed=failed,costs={m:total(*a)for m,a in costs.items()},
                comparisons=comparisons,means={h:mean(z)for h,z in q.items()},values=q,subset=detail)


if __name__=='__main__':
    v=collect()
    commit_once(path('supplement'),pack(v))
    print(v['grades'],v['failed'],len(v['comparisons']))
