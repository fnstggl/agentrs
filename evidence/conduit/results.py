"""Audit the delivered panel, with unchanged failures and history pairing."""
from collections import defaultdict
import gzip,json
from math import fsum,ceil,log
from .records import FIRST,RULES,DESIGNS,read,path,canonical,commit_once,pack,require,eligible,total
from gauge.results import delta,totals,RAD

CHECKS=('identity','restore','retrace','guide-restore','block-replay','block-restore')
LIVES=('live','guided','block-guided')
CUTS={'live':('cut','sham'),'guided':('guide-cut','guide-sham'),
      'block-guided':('block-cut','block-sham')}


def save(stage,data):
    p=path(stage)
    if p.exists():
        require(gzip.decompress(p.read_bytes())==canonical(data),stage)
    else:
        commit_once(p,pack(data))


def summarize():
    buckets=defaultdict(list)
    work=defaultdict(list)
    def add(part,label,stage,first=FIRST):
        rows=read('grade-'+stage,first)
        for (g,k),t in rows.items():
            for m,caps in t['arms'].items():
                if stage.startswith('learn-') and m=='random':
                    m='scramble'
                for n,z in caps.items():
                    require(z['q']==(z['hits']/4096 if z['ok'] else 0.),'grade')
                    buckets[part,label,k,n,m].append(z)
    for name in DESIGNS:
        for z in read('buy-'+name).values():
            work['acquire/'+name].append(z['cost'])
        for s in ('fit','pool')+(() if name=='density' else ('learn','revise','conditional')):
            stage=s+'-'+name
            add('main',name,stage)
            for t in read(stage).values():
                for k,z in t['arms'].items():
                    label='scramble' if s=='learn' and k=='random' else k
                    work[name+'/'+label].append(z['cost'])
    for name in ['shared','stranger']:
        add('receive',name,'receive-'+name,FIRST+100)
    add('late','delayed','late',FIRST+200)
    add('service','uniform','service')
    units=defaultdict(dict)
    quality=defaultdict(dict)
    bills=defaultdict(dict)
    for (part,label,k,n,m),v in buckets.items():
        require(len(v)==8,('membership',part,label,k,n,m))
        code='/'.join((part,label,k,n))
        values=[z['q'] for z in v]
        units[code][m]=values
        def avg(key):
            return fsum(z[key] for z in v)/8
        quality[code][m]=dict(percent=100*fsum(values)/8,failed=sum(not z['ok'] for z in v),
            met=sum(y>=.95 for y in values),perfect=sum(y==1 for y in values),
            floor=int(sum(z['floor'] for z in v)),iid=100*avg('first')/2048,
            repeat=100*(avg('hits')-avg('first'))/2048,tail=100*avg('tail')/2048)
        if part=='service':
            bills[code][m]=[z['cumulative']['cpu'] for z in v]
        work[part+'/calibrate'].extend(z['fee'] for z in v)
        work[part+'/execute'].extend(z['execution'] for z in v)
    effects={}
    for code,cells in units.items():
        part,name,k,n=code.split('/')
        def compare(a,b):
            require(a!=b and a in cells and b in cells,'comparison')
            effects[code+'/'+a+'/'+b]=delta(cells[a],cells[b])
        if part=='main' and name!='density':
            for a in LIVES:
                cut,sham=CUTS[a]
                for b in cells:
                    if a!=b and b not in CHECKS and b!='oracle':
                        compare(a,b)
                compare(sham,cut)
                compare(cut,'library')
            compare('block-guided','free-guided')
            if n=='32':
                for a in LIVES:
                    for b in ['long-center-cold','block-center-cold','role-cold','search-cold']:
                        compare(a+'-cold',b)
        if part=='receive':
            for b in ['local','delete','wrong']:
                compare('intact',b)
            require(cells['local']==cells['delete'] and cells['intact']==cells['restore'],'transfer')
        if part=='late' and n=='32':
            for b in cells:
                if b!='open':
                    compare('open',b)
        if part=='service' and 'retain' in cells:
            for b in cells:
                if b!='retain':
                    compare('retain',b)
                    effects[code+'/seconds/'+b+'/retain']=delta(
                        [min(5,z)/5 for z in bills[code][b]],
                        [min(5,z)/5 for z in bills[code]['retain']])
    require(len(effects)<50000,'allocation')
    count={part:sum(len(v) for key,v in buckets.items() if key[0]==part)
           for part in ['main','receive','late','service']}
    return dict(quality=quality,units=units,service_cpu=bills,total=count,
                costs={k:totals(v) for k,v in work.items()},tests=len(effects),
                excludes_zero=sum(l>0 or u<0 for v,m,l,u in effects.values()),
                halfwidth=100*RAD,width_target=ceil(2*log(100000/.05)*256)),effects


if __name__=='__main__':
    report,effects=summarize()
    save('scores',report)
    save('contrasts',effects)
    print({k:v for k,v in report.items() if k not in ('units','service_cpu','costs','quality')})
