"""Preserve every delivered Q and group-level difference, including no change."""
from collections import defaultdict
from .records import read,require,RULES,units,path,pack,commit_once,total,eligible,digest,canonical
from .results import compare,mean,FAMILY
from .service import MODES,STEPS


def collect():
    cuts,service,reuse,late=[read(key)for key in ('cuts','service','reuse','late')]
    samples=defaultdict(list)
    bills=defaultdict(list)
    failed=0
    maximum=0
    for g,k in units():
        def keep(label,v):
            nonlocal failed,maximum
            s=v['score']
            require(s['artifact']==v['body']['sha']==digest(v['body']['raw'].encode()),'body')
            fee=total(v['charge'],s['fee'])
            if s['ok']:
                require(eligible(fee) and s['q']==sum(s['strata'])/3072,'score')
            else:
                failed+=1
                require(s['q']==0.,'miss')
            maximum=max(maximum,fee['cpu'])
            bills[label].append(fee)
            samples[k+'/'+label].append(s['q'])
        key=g,k
        for m,v in cuts[key]['arms'].items():
            for n,q in v['scores'].items():
                keep('cuts/'+m+'/'+n,dict(body=v['body'],charge=v['charge'],score=q))
        bills['service/buy'].append(service[key]['buy'])
        for m,z in service[key]['arms'].items():
            for n,v in z.items():
                keep('service/'+m+'/'+n,v)
        u=reuse[key]
        for field in ('buy','fit','head','strip'):
            bills['reuse/source/'+field].append(u['source'][field])
            bills['reuse/misleading/'+field].append(u['misleading'][field])
        bills['reuse/buy'].append(u['tape']['cost'])
        for m,v in u['arms'].items():
            keep('reuse/'+m,v)
        bills['late/mutation'].append(late[key]['mutation']['cost'])
        t=late[key]
        for name,v in t['tapes'].items():
            require(v['sha']==digest(canonical([v['x'],v['y']])),'late tape')
            if name!='repeat':
                bills['late/buy/'+name].append(v['increment'])
        for m,v in t['arms'].items():
            row=t['tapes'][v['source']]
            require(v['score']['prefix']==v['work']['input']==row['sha'],'paid')
            keep('late/'+m,v)
    intervals={}
    for k in RULES:
        def pair(label,a,b):
            aa=k+'/'+label+'/'+a
            bb=k+'/'+label+'/'+b
            intervals[aa+'/'+b]=compare(samples[aa],samples[bb])
        for n in ('16','32'):
            for m in ('revert','anchor','memory','sham','restored'):
                pair('cuts','original/'+n,m+'/'+n)
            pair('cuts','sham/'+n,'revert/'+n)
        for n in STEPS:
            for m in MODES:
                if m!='retained' and (m!='final' or n==32):
                    pair('service','retained/'+str(n),m+'/'+str(n))
        for m in ('start','frozen','fresh','repeat','neutral','truncate','vote','whole','peak','projection'):
            pair('late','reopen',m)
        for m in ('absent','deleted','wrong','restored','misleading'):
            pair('reuse','intact',m)
        pair('reuse','absent','misleading')
        for m in ('fresh','cache','fast','ordinary','increment'):
            def costs(mode):
                return [(v['buy']['cpu']+v['arms'][mode]['32']['cumulative']['cpu'])/25
                        for (g,h),v in service.items() if k==h]
            intervals[k+'/cpu/'+m]=compare(costs(m),costs('retained'))
    require(len(intervals)+2175+2775+400<=FAMILY,'allocation')
    groups=[(g,k)for (g,k),v in late.items() if v['late']]
    detail={}
    for k in RULES:
        chosen=[late[p]['arms']for p in groups if p[1]==k]
        if chosen:
            detail[k]={m:[r[m]['score']['q']for r in chosen]for m in chosen[0]}
    stats={}
    for mode in MODES:
        z=[u['arms'][mode] for u in service.values()]
        stats[mode]=dict(cpu=sum(u['32']['cumulative']['cpu']for u in z),
            bytes=max(v['work']['bytes']for u in z for v in u.values()),
            hits=sum(v['work']['reason']=='reuse'for u in z for v in u.values()))
    return dict(cost={m:total(*v) for m,v in bills.items()},max_cpu=maximum,failed=failed,
                grades=sum(map(len,samples.values())),service=stats,late=groups,
                subset=detail,comparisons=intervals,scores=samples,means={k:mean(v)for k,v in samples.items()})


if __name__=='__main__':
    z=collect()
    commit_once(path('supplement'),pack(z))
    print(z['grades'],z['failed'],z['max_cpu'],len(z['comparisons']),len(z['late']))
