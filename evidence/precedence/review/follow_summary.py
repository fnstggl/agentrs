"""Cross-check the follow-up sections of scores and the paired comparisons."""
from collections import Counter,defaultdict
from itertools import combinations
from math import fsum,sqrt,log
from pathlib import Path
import json
import gzip
if __package__:
    from .follow_core import m,check
else:
    from follow_core import m,check


def read(root,stage):
    return json.loads(gzip.decompress((root/(stage+'.json.gz')).read_bytes()))


def paired(u,v):
    check(len(u)==len(v)==8,'history pairing')
    d=[x-y for x,y in zip(u,v)]
    avg=fsum(d)/8
    r=sqrt(log(2*50000/.05)/4)
    return [d,avg*100,100*max(avg-r,-1),100*min(avg+r,1)]


def run(root):
    scores=read(root,'scores')
    effects=read(root,'contrasts')
    units=defaultdict(lambda:defaultdict(list))
    charges=defaultdict(list)
    clocks=defaultdict(lambda:defaultdict(list))
    counts=Counter()
    storage=Counter()
    def row(stage,law,key,n,data):
        units['/'.join((stage,law,n))][key].append(data)
        charges[stage+'/head'].append(data['fee'])
        charges[stage+'/grade'].append(data['execution'])
        counts[stage]+=1
    for stage in ('late','narrow','receive','service'):
        fits=read(root,stage)
        marks=read(root,'grade-'+stage)
        for t,q in zip(fits,marks,strict=True):
            k=t['k']
            if 'methods' not in t:
                charges[stage+'/acquire'].append(t.get('acquire',t.get('cost')))
            for name,answers in q['arms'].items():
                if stage!='service':
                    program=t['arms'][name]
                    charges[stage+'/'+name].append(program['cost'])
                    if 'local' in q:
                        row(stage+'-own',k,name,str(program['n']),q['local'][name])
                for n,d in answers.items():
                    row(stage,k,name,n,d)
                    if stage=='service':
                        v=t['methods'][name][n]
                        storage[name]=max(storage[name],len(m.canonical(v['state'])))
                        charges['service/'+name+'/'+n].append(d['cumulative'])
                        if n=='32':
                            clocks[k][name].append(min(1.,d['cumulative']['cpu']/5))
        del fits,marks
    check(storage==scores['max_storage'],'storage')
    def keys(d,extra=()):
        return {k for k in d if k.split('/')[0] in set(counts)|set(extra)}
    check(set(units)==keys(scores['units'])==keys(scores['quality']),'cells')
    check(set(charges)==keys(scores['costs']),'price fields')
    check(all(scores['counts'][k]==v for k,v in counts.items()),'units')
    for k,fees in charges.items():
        values=dict(n=len(fees),kib=max(v['kib'] for v in fees),
                    cpu=fsum(v['cpu'] for v in fees),maximum=max(v['cpu'] for v in fees),
                    wall=fsum(v['wall'] for v in fees))
        check(values==scores['costs'][k],('work',k))
    seen=set()
    intervals=0
    for k,arms in units.items():
        u={}
        quality={}
        for method,items in arms.items():
            u[method]=[d['hits']/9216 if d['ok'] else 0. for d in items]
            quality[method]=dict(percent=fsum(u[method])/8*100,
                met=sum(v>=.95 for v in u[method]),perfect=sum(v==1 for v in u[method]),
                floor=sum(d['floor'] for d in items),failed=sum(not d['ok'] for d in items),
                exact=100*sum(d['exact'] for d in items)/2048,
                tail=100*sum(d['tail'] for d in items)/(8*3072))
        check(u==scores['units'][k] and quality==scores['quality'][k],('quality',k))
        for a,b in combinations(sorted(arms),2):
            label=f'{k}/{a}/{b}'
            check(effects[label]==paired(u[a],u[b]),('paired',label))
            seen.add(label)
            intervals+=int(effects[label][2]>0 or effects[label][3]<0)
    for k,d in clocks.items():
        for key in set(d)-{'retain','single','final'}:
            label=f'cpu/{k}/{key}/retain'
            check(effects[label]==paired([.8*v for v in d[key]],d['retain']),('cpu',label))
            seen.add(label)
            intervals+=int(effects[label][2]>0 or effects[label][3]<0)
    check(seen==keys(effects,('cpu',)),'comparisons')
    return dict(stages=counts,grade_units=sum(counts.values()),comparisons=len(seen),
                exclude_zero=intervals,price_groups=len(charges),cells=len(units),storage=storage)


if __name__=='__main__':
    print(m.canonical(run(Path('precedence'))).decode())
