"""Paired estimates for the conventional interventions and recipient diagnostics."""
from collections import defaultdict
from .records import (read,RULES,FIRST,units,canonical,digest,total,require,eligible,
                      path,commit_once,pack)
from .results import mean,compare,FAMILY
from .service import STEPS,MODES


def collect():
    cuts,service=read('cuts'),read('service')
    reuse,credit=read('reuse',FIRST+1000),read('credit',FIRST+1000)
    late=read('late',FIRST+2000)
    costs=defaultdict(list)
    q=defaultdict(list)
    detail={}
    failed=count=0
    for g,k in units():
        def keep(tag,a,r):
            nonlocal failed,count
            require(r['artifact']==a['body']['sha']==digest(a['body']['raw'].encode()),'artifact')
            require(r['q']==(r['hits']/4096 if r['ok']else 0.) and r['hits']==sum(r['strata']),'score')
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
        v=late[g+2000,k]
        for m,a in v['arms'].items():
            require(a['work']['input']==a['score']['prefix']==v['tapes'][a['source']]['sha'],'late input')
            keep('late/'+m,a,a['score'])
        costs['late/mutation'].append(v['mutation']['charge'])
        for t in v['tapes'].values():
            costs['late/buy'].append(t['cost'])
        b=credit[g+1000,k]
        v=reuse[g+1000,k]
        require(b['sha']==v['tape']['sha'],'receiver')
        for m,a in v['arms'].items():
            keep('reuse/'+m,a,a['score'])
        costs['reuse/buy'].append(v['tape']['cost'])
        for m in ('buy','fit','head','strip'):
            costs['reuse/source/'+m].append(v['source'][m])
        costs['credit'].append(b['charge'])
        for m,a in b['report'].items():
            for j in ('forced','diagnostic','maximum'):
                q[k+'/validation/'+m+'/'+j].append(a[j]/4096)
            require(a['local']==v['arms']['absent']['score']['hits'],'default')
            if m!='wrong':
                key='always'if m=='intact'else'always-misleading'
                require(a['forced']==v['arms'][key]['score']['hits'],'forced')
    comparisons={}
    for k in RULES:
        def pair(a,b):
            comparisons[k+'/'+a+'_'+b]=compare(q[k+'/'+a],q[k+'/'+b])
        for n in ('16','32'):
            for m in ('removed','sham','restored'):
                pair('cuts/original/'+n,'cuts/'+m+'/'+n)
            pair('cuts/sham/'+n,'cuts/removed/'+n)
        for m in ('frozen','start','fresh','repeat','truncate','neutral','rival'):
            pair('late/reopen','late/'+m)
        for m in ('absent','deleted','wrong','restored','misleading','always'):
            pair('reuse/intact','reuse/'+m)
        for m in ('misleading','always-misleading','always'):
            pair('reuse/absent','reuse/'+m)
        for m in ('intact','wrong','misleading'):
            pair('validation/'+m+'/diagnostic','reuse/absent')
            pair('validation/'+m+'/forced','reuse/absent')
        for n in STEPS:
            for m in MODES:
                if m!='increment' and (m!='final' or n==32):
                    pair('service/increment/'+str(n),'service/'+m+'/'+str(n))
        details=[r for (g,h),r in late.items()if h==k and r['late']]
        if details:
            detail[k]={m:[r['arms'][m]['score']['q']for r in details]for m in details[0]['arms']}
    require(len(comparisons)+2275<=FAMILY,'allocation')
    return dict(grades=count,failed=failed,costs={m:total(*a)for m,a in costs.items()},
                comparisons=comparisons,means={h:mean(z)for h,z in q.items()},values=q,subset=detail)


if __name__=='__main__':
    v=collect()
    commit_once(path('supplement'),pack(v))
    print(v['grades'],v['failed'],len(v['comparisons']))
