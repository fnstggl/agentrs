"""Separate conditional revision, transfer and cumulative service from frozen advancement."""
from collections import defaultdict
from itertools import combinations
import gzip,json
from math import fsum
from . import service,late
from .records import read,require,eligible,total,digest,path,canonical
from .results import save,totals,FAMILY,delta


def analyze():
    costs=defaultdict(list)
    values=defaultdict(lambda:defaultdict(list))
    first={}
    late_units={}
    skipped=defaultdict(int)
    files={}
    misses=defaultdict(int)
    sizes=defaultdict(int)

    def load(name):
        files[name]=digest(path(name).read_bytes())
        return read(name)

    def check(stage,key,method,r,ok):
        require(r['ok']==ok and r['q']==(sum(r['strata'])/256 if ok else 0.),'eligibility')
        misses[stage]+=int(not ok)
        values[stage+'/'+key][method].append(r['q'])
        costs[stage+'/head'].append(r['fee'])
        costs[stage+'/execution'].append(r['execution'])

    arrival=load('buy-late')
    for i,v in load('late').items():
        t=arrival[i]
        g,k=i
        require(t['sha']==v['sha'] and t['installation']==v['installation']==g+2000,'reserve')
        for name in ('cost','replay'):
            costs['late/'+name].append(t[name])
        first[str(g)+'/'+k]=v['first']
        unit={}
        for m,x in v['branches'].items():
            require(x['sha']==late.tape(t,m)['sha'],'arrival')
            for q,a in x['grades'].items():
                f=x['programs'][q]
                require(f['sha']==a['artifact']==digest(f['raw'].encode()) and
                        a['prefix']==x['sha'],'release')
                charge=total(f['cost'],a['fee'])
                costs['late/charged_fit_head'].append(charge)
                check('late',k,m+'-'+q,a,t['ok'] and eligible(charge))
                unit[m+'-'+q]=a['q']
        f=v['first']['learned']
        if f and f['order']>16:
            late_units[str(g)+'/'+k]=dict(order=f['order'],q=unit)

    buy=load('buy-rival')
    donor=load('revised-rival')
    grades=load('grade-revised-rival')
    tx=load('buy-reuse')
    for i,t in load('reuse').items():
        g,k=i
        a=tx[i]
        require(t['sha']==a['sha'] and t['installation']==a['installation']==g+1000,'recipient')
        s=donor[i]['arms']['learned']
        h=grades[i]['arms']['learned']['16']
        require(t['original']==s['sha']==h['artifact'] and h['ok'] and
                t['other']==donor[g,'Dwell' if k=='Yield' else 'Yield']['arms']['learned']['sha']
                and s['prefix']==h['prefix'],'giver')
        costs['donor/buyer'].append(buy[i]['cost'])
        costs['donor/fit'].append(s['cost'])
        costs['donor/head'].append(h['fee'])
        for m in ('strip','other_strip','rewire','fit'):
            costs['reuse/'+m].append(t[m])
        for m in ('cost','replay'):
            costs['reuse/'+m].append(a[m])
        for m,v in t['outcome'].items():
            sizes[m]+=len(bytes.fromhex(v['wire']))
            r=v['result']
            require(r['prefix']==a['sha'] and v['cost']==total(t['fit'],v['bind']),'recipient bill')
            fee=total(v['cost'],r['fee'])
            costs['reuse/charged_fit_head'].append(fee)
            check('reuse',k,m,r,a['ok'] and eligible(fee))
        for left,right in [('absent','deleted'),('intact','restore')]:
            require(all(t['outcome'][left]['result'][x]==t['outcome'][right]['result'][x]
                        for x in ('artifact','prediction')),'symmetry')

    pulse=load('buy-pulse')
    for i,t in load('service').items():
        k=i[1]
        require(pulse[i]['sha']==t['sha'],'same acquisition')
        costs['service/setup'].append(t['initial'])
        costs['service/final'].append(t['final'])
        for m in service.METHODS:
            bills=[]
            for n in service.DEADLINES:
                q=t['steps'][str(n)][m]
                r=q['score']
                bills.extend([q['charge'],r['fee']])
                require(q['cumulative']==total(*bills),'sum')
                ok=pulse[i]['ok'] and eligible(total(*bills[-2:])) and eligible(total(*bills),20)
                check('service',k+'/'+str(n),m,r,ok)
                if q['work']['skip']=='matches':
                    skipped[m]+=1
            costs['service/'+m].append(total(*bills))
            values['cpu/'+k][m].append(min(1.,total(*bills)['cpu']/20))
        require(t['single_ok']==(pulse[i]['ok'] and eligible(t['final'])),'single call')
    effects={}
    means={}
    for label,d in values.items():
        require(all(len(v)==8 for v in d.values()),'pairing')
        if label.startswith('cpu/'):
            for m in sorted(set(d)-{'warm'}):
                effects[label+'/'+m+'/warm']=delta([.8*x for x in d[m]],d['warm'])
        else:
            means[label]={m:100*fsum(v)/8 for m,v in d.items()}
            for a,b in combinations(sorted(m for m in d if not m.startswith('audit-')),2):
                effects[label+'/'+a+'/'+b]=delta(d[a],d[b])
    base=json.loads(gzip.decompress(path('scores').read_bytes()))
    require(base['comparisons']+len(effects)<=FAMILY,'allocation')
    return dict(files=files,units=values,percent=means,first=first,delayed=late_units,
                effects=effects,comparisons=len(effects),misses=misses,
                excludes_zero=sum(l>0 or h<0 for x,m,l,h in effects.values()),
                wire_bytes=sizes,matched_blocks=skipped,costs={m:totals(a)for m,a in costs.items()})


if __name__=='__main__':
    d=analyze()
    save('diagnostics',d)
    print({k:d[k]for k in ('comparisons','excludes_zero','misses','wire_bytes','matched_blocks')})
    print('first after 16',len(d['delayed']))
