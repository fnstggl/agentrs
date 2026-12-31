"""Link both new populations to their donors without increasing the number of groups."""
from collections import defaultdict
import gzip
from itertools import combinations
import json
from math import fsum
from gauge.results import delta,totals,FAMILY
from .records import (path,read,units,canonical,digest,total,eligible,require,pack,commit_once)
from .late import prefix


def analyze():
    names=('buy-rival','grade-joint-rival','joint-rival','buy-late','late','buy-reuse','reuse','guard')
    data={s:read(s) for s in names}
    scores=json.loads(gzip.decompress(path('scores').read_bytes()))
    charges=defaultdict(list)
    units_by_key=defaultdict(lambda:defaultdict(list))
    failures=defaultdict(int)
    first={}
    last={}
    changed=defaultdict(int)
    wires=0

    def add(label,k,n,m,a,r,bill):
        q=r['q']
        require(r['ok']==(eligible(a) and eligible(total(bill,r['fee']))) and
                q==(sum(r['strata'])/1536 if r['ok'] else 0.),'fee or grade')
        failures[label]+=int(not r['ok'])
        charges[label+'/head'].append(r['fee'])
        charges[label+'/consumer'].append(r['execution'])
        charges[label+'/fit_with_head'].append(total(bill,r['fee']))
        units_by_key['/'.join([label,k,n])][m].append(q)

    def equal(row,a,b):
        for key in ('artifact','feature','head','prediction','errors','strata','q'):
            require(row[a]['result'][key]==row[b]['result'][key],key)

    for i in units():
        g,k=i
        t,v=data['buy-late'][i],data['late'][i]
        require(t['sha']==v['sha']==digest(canonical([t['x'],t['y']])) and
                t['installation']==v['installation']==g+2000,'delayed join')
        charges['late/buyer'].append(t['cost'])
        charges['late/replay'].append(t['replay'])
        key=str(g)+'/'+k
        first[key]=v['first']
        if v['first'] and v['first']['order']>24:
            z=v['decisions']['32']
            last[key]={m:r['result']['q'] for m,r in z.items()}
        for n,row in v['decisions'].items():
            if n!='24':
                equal(row,'restore','frozen')
                require(row['sham']['result']['prediction']==row['frozen']['result']['prediction'],'sham')
            if n=='32':
                equal(row,'audit','reopen')
            for m,x in row.items():
                s=v['entries'][x['key']]
                r=x['result']
                require(r['prefix']==prefix(t,int(n),m)['sha'] and
                        digest(s['raw'].encode())==s['sha']==r['artifact'],'late binding')
                add('late',k,n,m,t['cost'],r,s['cost'])

        t,u,w=data['buy-reuse'][i],data['reuse'][i],data['guard'][i]
        require(t['sha']==u['sha']==w['sha']==digest(canonical([t['x'],t['y']])) and
                t['installation']==u['installation']==g+1000,'reuse join')
        for role,j in (('donor',i),('other',(g,'Static' if k=='Sticky' else 'Sticky'))):
            a=data['buy-rival'][j]
            s=data['joint-rival'][j]
            b=data['grade-joint-rival'][j]
            h=b['arms']['learned']['16']
            f=s['arms']['learned']
            require(a['sha']==s['sha']==b['sha'] and
                    h['prefix']==digest(canonical([a['x'][:16],a['y'][:16]])) and
                    u[role]['artifact']==f['sha']==h['artifact'] and
                    u[role]['discovery']==f['cost'] and h['ok'],'donor link')
            charges[role+'/strip'].append(u[role]['strip'])
            if role=='donor':
                charges['donor/buy32'].append(a['cost'])
                charges['donor/fit16'].append(f['cost'])
                charges['donor/head16'].append(h['fee'])
        require(u['wire_bytes']==len(canonical(u['donor']['wire'])),'message size')
        wires+=u['wire_bytes']
        charges['recipient/buyer'].append(total(*t['bills']))
        for n in ('3','4'):
            j=int(n)
            sha=digest(canonical([t['x'][:j],t['y'][:j]]))
            charges['guard/check_once'].append(w['steps'][n]['check'])
            for label,src in [('reuse',u),('guard',w)]:
                row=src['steps'][n]['arms']
                for pair in [('intact','restore'),('deleted','absent'),('misleading','wrong')]:
                    equal(row,*pair)
                for m,x in row.items():
                    r=x['result']
                    require(r['prefix']==sha,'recipient head')
                    add(label,k,n,m,total(*t['bills'][:j]),r,x['cost'])
                    charges[label+'/fit'].append(x['cost'])
                    if label=='guard':
                        p=u['steps'][n]['arms'][m]
                        require(x['cost']==total(w['steps'][n]['check'],p['cost']),'guard fee')
                        old=p['result']
                        for a in ('artifact','prediction'):
                            changed[a]+=int(r[a]!=old[a])
                        changed['better' if r['q']>old['q'] else
                                'worse' if r['q']<old['q'] else 'equal']+=1
    effects={}
    means={}
    for key,d in sorted(units_by_key.items()):
        require(all(len(v)==8 for v in d.values()),'pairing')
        means[key]={m:100*fsum(v)/8 for m,v in d.items()}
        for a,b in combinations(sorted(set(d)-{'audit'}),2):
            effects['/'.join((key,a,b))]=delta(d[a],d[b])
        if key.startswith('guard/'):
            for m,v in d.items():
                effects[key+'/'+m+'/original']=delta(v,units_by_key[key.replace('guard','reuse')][m])
    require(len(effects)+scores['comparisons']<=FAMILY,'allocation')
    return dict(files={s:digest(path(s).read_bytes()) for s in names+('scores',)},
                misses=failures,bills={m:totals(v) for m,v in charges.items()},primary_bytes=wires,
                changes=changed,first=first,post24=last,post24_difference_range=[-1,1],
                units=units_by_key,percent=means,effects=effects,comparisons=len(effects),
                excludes_zero=sum(l>0 or h<0 for x,m,l,h in effects.values()))


if __name__=='__main__':
    x=analyze()
    p=path('diagnostics')
    if p.exists():
        require(gzip.decompress(p.read_bytes())==canonical(x),'diagnostics')
    else:
        commit_once(p,pack(x))
    print({k:x[k] for k in ('misses','primary_bytes','changes','post24','comparisons','excludes_zero')})
