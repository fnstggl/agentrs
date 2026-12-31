"""Read the new gauge purchase records, costs and within-buyer grades."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
import math
import numpy as np
from gauge.review import gauge_source as s, grade_check as conventional

check=s.check
BUYERS=('horizon','myopic','scrambled','blind','variance','joint')
MODES=('fit','learn','preserve')
HORIZONS=(('16','16',''),('frozen','32',''),('cold','32','-cold'))
CUTS=('history','format','interaction','sham','restore')


@lru_cache(None)
def menu(slot):
    return [[4*slot+v if v<4 else 28+v for v in template] for template in conventional.PATTERNS]


def order_log(t,again,buyer,summary):
    x,y=t['x'],t['y']
    check(t['sha']==s.sha([x,y])==again['sha'] and again['actions']==0,'tape')
    check(t['prices']=={'16':s.bill(16),'32':s.bill(32)},'price')
    check(again['seal']==s.sha({k:v for k,v in t.items() if k not in ('g','k','cost')}),'replay')
    check(len(x)==len(y)==32,'count')
    rng=s.stream(t['g']+100000)
    env=s.hidden(t['g'],t['k'])
    for i,(w,a,r) in enumerate(zip(x,y,t['orders'],strict=True)):
        v=r['message']
        check(v['context']==s.sha([x[:i],y[:i]]) and r['seal']==s.sha(v)
              and r['reply']==s.sha(a) and v['word']==w,'order seal')
        s.legal(w)
        check(s.reply(env,w,rng.random(8))==a and all(type(q) is int for q in a),'noisy display')
        if i<2:
            check(w==s.OPEN[i] and v['offer'] is None,'initial')
        else:
            m=menu((i-2)%8)
            j=v['offer']
            check(type(j) is int and 0<=j<16 and m[j]==w,'menu choice')
            if i<6:
                check(j==10,'common start')
            else:
                d=v['detail']
                q=d['values']
                check(d['menu']==s.sha(m) and len(q)==16 and np.isfinite(q).all()
                      and j==int(np.argmax(q)),'reported maximum')
                summary['ties']+=int(q.count(q[j])>1)
                summary['offers']+=16
        check(len(v['prediction'])==8 and all(0<=a<=1 for a in v['prediction']),'forecast')
    summary.update(orders=32,actions=320,responses=256)


def checks(buyer):
    tapes,repeat,fit,graded=[s.read(st+'-'+buyer) for st in ('tapes','check','fit','grade-fit')]
    counts=Counter()
    for t,r,f,grade in zip(tapes,repeat,fit,graded,strict=True):
        order_log(t,r,buyer,counts)
        cold=conventional.cold(t,f,None,buyer,counts)
        src,alpha,beta=conventional.a.generator(t['g'],t['k'])
        check(grade['reference']['spec']==src,'reference')
        for entry in [*cold.values(),grade['reference']]:
            conventional.a.vm(entry)
    return counts


def bill_summary(records):
    return dict(n=len(records),cpu=math.fsum(v['cpu'] for v in records),
                wall=math.fsum(v['wall'] for v in records),peak=max(v['kib'] for v in records),
                maximum=max(v['cpu'] for v in records))


def scorecard(buyer):
    fees=defaultdict(list)
    cells=defaultdict(list)
    sizes=Counter()
    tapes=s.read('tapes-'+buyer)
    for t,r in zip(tapes,s.read('check-'+buyer),strict=True):
        fees['buy'].append(t['cost'])
        fees['playback'].append(r['cost'])
    identical=Counter()
    for stage in MODES:
        raw=s.read(stage+'-'+buyer)
        grades=s.read('grade-'+stage+'-'+buyer)
        for t,f,u in zip(tapes,raw,grades,strict=True):
            arms=f['arms'].copy()
            if stage=='fit':
                arms['oracle']=u['reference']
            for z in f['logs'].values():
                fees[stage+'-all'].append(z['all'])
            fees[stage+'-execute'].extend(u['execution'].values())
            if stage=='preserve':
                fees['examiner'].append(u['diagnostic'])
            check(arms.keys()==u['arms'].keys(),'membership')
            for m,entry in arms.items():
                by_cap=u['arms'][m]
                ok=s.cost(entry['cost'],5) and s.cost(t['cost'],10)
                fees[stage+'-arm'].append(entry['cost'])
                check(set(by_cap)==({'32'} if m.endswith('-cold') else {'16','32'}),'deadline')
                if '16' in by_cap:
                    check(by_cap['16']['test']==by_cap['32']['test'],'frozen behavior')
                    identical[stage+'_unchanged_prediction']+=int(
                        by_cap['16']['prediction']==by_cap['32']['prediction'])
                for n,z in by_cap.items():
                    check(z['ok']==ok and z['artifact']==entry['sha'] and (ok or z['q']==0),'cap')
                    fees[stage+'-calibrate'].append(z['cost'])
                    cells[(t['k'],stage,n,m)].append(z)
                if stage!='fit' and m.removesuffix('-cold') in CUTS:
                    reference='live' if stage=='learn' else 'both'
                    source=reference+('-cold' if m.endswith('-cold') else '')
                    ref=arms[source]
                    key=m.removesuffix('-cold')
                    sizes[stage+'_'+key]+=int(any(entry[q]!=ref[q] for q in ('units','cells','nodes')))
                    if key in ('sham','restore'):
                        for n,v in by_cap.items():
                            check(v['prediction']==u['arms'][source][n]['prediction'],'sham or restore')
    for batch in fees.values():
        for f in batch:
            s.cost(f)
    charges={name:bill_summary(v) for name,v in fees.items()}
    rollup={}
    for k,values in cells.items():
        check(len(values)==8,'law count')
        rollup['/'.join((buyer,k[0],k[2],k[1]+'-'+k[3]))]=dict(
               group=[q['q'] for q in values],points=100*math.fsum(q['q'] for q in values)/8,
               met=sum(q['q']>=.95 for q in values),failed=sum(not q['ok'] for q in values),
               exact=sum(q['exact'] for q in values),
               **{f:math.fsum(q[f] for q in values)/8 for f in ('front','tail','mse')})
    return cells,charges,sizes,identical,rollup


def effect(x,y):
    d=[a-b for a,b in zip(x,y,strict=True)]
    return [round(100*math.fsum(d)/len(d),7),sum(v>0 for v in d),sum(v<0 for v in d)]


def scientific(cells):
    def pts(k,mode,n,name):
        return [q['q'] for q in cells[k,mode,n,name]]
    output={}
    for k in ('Filter','Flux'):
        for horizon,cap,tag in HORIZONS:
            primary=pts(k,'preserve',cap,'both'+tag)
            out={}
            refs=[('fit','best'),('fit','marginal'),('fit','memoryless'),('learn','live'),
                  ('preserve','likelihood'),('preserve','early'),('preserve','both')]
            for stage,name in refs:
                v=pts(k,stage,cap,name+tag)
                out[stage+'-'+name]=round(math.fsum(v)/8,8)
            for key in CUTS[:3]:
                out['minus_'+key]=effect(primary,pts(k,'preserve',cap,key+tag))
            output[k+'/'+horizon]=out
    return output
