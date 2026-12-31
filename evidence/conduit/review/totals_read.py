"""Group-level readback from raw masks, release bindings and recorded charges."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path
import numpy as np
from conduit.review import conduit_math as c, secondary_math as sec, transfer_read as recv

check=c.check
MAIN=('fit','pool','learn','revise','conditional')
RANGES={'main':692200,'service':692200,'late':692400,'receive':692300}
PRIME={'live','guided','block-guided'}
SKIP={'oracle','restore','block-restore','guide-restore','block-replay','identity','retrace'}
WIDTH=math.sqrt(2*math.log(2*50000/.05)/8)


def roster(stage,policy):
    both=lambda x:x|{s+'-cold' for s in x}
    if stage=='fit':
        return both(set('old library single random tree search'.split())|({'routes'} if policy=='design' else set()))
    if stage=='pool':
        return both({'mass','role'})
    if stage=='learn':
        return both(set('live empirical pool recent ridge'.split()))|set(
            'identity prior0 prior100 prior10000 random repeat restore sham shift cut'.split())
    if stage=='revise':
        return both(set('broad guided marginal product unguided'.split()))|set(
            'blank guide-cut guide-restore guide-sham permute rehearsal retrace rotated'.split())
    if stage=='conditional':
        rules='guided first center blank rotated rehearsal marginal permute product'.split()
        return both({k+'-'+r for k in ('block','free') for r in rules}|{'long-center','long-guided'})|set(
            'block-cut block-sham block-replay block-restore'.split())
    if stage=='service':
        return set('early erase cache final retain fresh incremental memo'.split())
    if stage=='late':
        return set('open frozen held replay neutral fresh long'.split())
    return set('local intact delete restore wrong'.split())


def stamps(family,m):
    if family=='service':
        return {'early':[0,1,2],'final':[32]}.get(m,[4,8,16,32])
    if family=='late':
        return [16,32] if m=='frozen' else [32]
    if family=='main':
        return [32] if m.endswith('-cold') else [16,32]
    return [12]


def masks(r,gold,ok):
    raw=bytes.fromhex(r['mask'])
    hits=np.unpackbits(np.frombuffer(raw,dtype='u1')).reshape(256,16)
    n=int(hits.sum())
    pred=hits^gold^1
    bit=pred^r['head']
    check(r['head'] in (0,1) and r['feature']==c.sha(bit.tobytes()) and
          r['prediction']==c.sha(pred.tobytes()),'prediction/feature linkage')
    check(r['floor']==c.floors(bit,gold)[0] and r['ok']==ok and
          r['hits']==n and r['first']==hits[:128].sum() and r['tail']==hits[:,8:].sum()
          and r['q']==(n/4096 if ok else 0.),'mask totals')
    return int.from_bytes(raw,'big') if ok else 0


def check_near(a,b,where):
    if isinstance(a,dict):
        check(set(a)==set(b),(where,'keys',set(a)^set(b)))
        for k,v in a.items():
            check_near(v,b[k],where+'/'+str(k))
    elif isinstance(a,(tuple,list)):
        check(len(a)==len(b),where)
        for i,v in enumerate(a):
            check_near(v,b[i],where+'/'+str(i))
    else:
        check(a==b or (isinstance(a,float) and math.isclose(a,b,rel_tol=2e-13,abs_tol=2e-13)),(where,a,b))


def join(t,z,r,family,stage,policy):
    check(t['sha']==z['sha']==r['sha'] and t['ok']==c.eligible(t['cost']),'tape join')
    x,y=t['x'],t['y']
    if family=='late':
        check(c.sha({a:t[a] for a in ('x','y','moves','branches')})==t['sha'] and
              len(x)==24 and t['moves']==1248 and set(t['branches'])=={'actual','neutral','replay'},
              'late tape')
        last=t['branches']['actual']
        x,y=x+last['x'],y+last['y']
    else:
        check(c.sha([x,y])==t['sha'] and t['moves']==26*len(x),'transactions')
    g,k=t['g'],t['k']
    check(len(x)==len(y)==(12 if family=='receive' else 32),'length')
    spec,h=recv.equipment(g,k,policy) if family=='receive' else c.draw(g,k)
    check(np.array_equal(c.feature(spec,x)^h,y),'billed answers')
    future=c.goals(g)
    truth=c.feature(spec,future)^h
    if family=='main':
        check(r['goal']==c.sha(future.astype('<i4').tobytes()) and r['gold']==c.sha(truth.tobytes()),
              'goal identity')
    programs=z['methods'] if family=='service' else z['arms']
    check(set(programs)==roster(stage,policy),'release membership')
    extras=r.get('extras',{})
    check(set(extras)==({'oracle'} if stage=='fit' else set()) and
          set(r['arms'])==set(programs)|set(extras),'grade membership')
    return x,y,truth,{**programs,**extras}


def releases(t,z,arm,grades,family,m,x,y):
    points=stamps(family,m)
    check(set(grades)==set(map(str,points)),'grade horizons')
    serving=family=='service'
    if serving:
        check(set(arm)==set(grades),'service clocks')
    bills=[z['load']] if serving and m not in ('early','incremental') else []
    fees=[]
    for n in points:
        report=grades[str(n)]
        program=arm[str(n)] if serving else arm
        check(c.sha(program['raw'].encode())==report['artifact']==program['sha'],'raw program')
        check(report['prefix']==c.sha([x[:n],y[:n]]),'head prefix')
        if serving:
            bills.append(program['build'])
            fees.append(report['fee'])
            check(c.total(*bills)==program['cost'] and report['moves']==26*n,'stored work')
            price=c.total(program['cost'],*fees)
            check(price==report['cumulative'],'cumulative service')
            context=report['prefix']
        else:
            prior=[]
            context=t['sha']
            if family=='main':
                k=32 if m.endswith('-cold') else 16
                context=c.sha([x[:k],y[:k]])
            if family=='late':
                width={'frozen':16,'held':24}.get(m,32)
                if m in ('held','open','replay','neutral'):
                    prior.append(z['arms']['frozen']['build'])
                    if m!='held':
                        prior.append(z['arms']['held']['build'])
                branch=t['branches'][m if m in ('neutral','replay') else 'actual']
                context=c.sha([(t[d]+branch[d])[:width] for d in ('x','y')])
            price=c.total(*prior,program['cost'],report['fee'])
        check(m=='oracle' or program['prefix']==context,('purchase prefix',family,m))
        c.eligible(report['execution'])
        yield n,report,price,t['ok'] and c.eligible(price)


def group_cost(v):
    return dict(cpu=math.fsum(r['cpu'] for r in v),wall=math.fsum(r['wall'] for r in v),
                kib=max(r['kib'] for r in v),maximum=max(r['cpu'] for r in v),n=len(v))


def reconstruct(root):
    units=defaultdict(lambda:defaultdict(dict))
    costs=defaultdict(list)
    stats=Counter()
    inputs={}
    def read(stage,start):
        rows=sec.read(root,stage,start)
        inputs[stage]=c.sha((root/(stage+'.json.gz')).read_bytes())
        return rows
    tapes={b:read('buy-'+b,c.START) for b in ('uniform','density','design')}
    for b,tape in tapes.items():
        costs['acquire/'+b]=[r['cost'] for r in tape]
    jobs=[(m,b,m+'-'+b) for b in tapes for m in (MAIN[:2] if b=='density' else MAIN)]
    jobs+=[('late','delayed','late'),('service','uniform','service')]
    jobs.extend(('receive',b,'receive-'+b) for b in ('shared','stranger'))
    for stage,b,name in jobs:
        family='main' if stage in MAIN else stage
        start=RANGES[family]
        fits=read(name,start)
        raw=read('grade-'+name,start)
        for t,z,r in zip(tapes.get(b,fits),fits,raw,strict=True):
            g,k=t['g'],t['k']
            x,y,gold,arms=join(t,z,r,family,stage,b)
            for m,arm in arms.items():
                alias='scramble' if stage=='learn' and m=='random' else m
                if family=='main' and m!='oracle':
                    costs[b+'/'+alias].append(arm['cost'])
                for n,row,price,ok in releases(t,z,arm,r['arms'][m],family,m,x,y):
                    hit=masks(row,gold,ok)
                    key='/'.join((family,b,k,str(n)))
                    check(g not in units[key][alias],'unique arm')
                    units[key][alias][g]=(row,hit,price['cpu'])
                    costs[family+'/calibrate'].append(row['fee'])
                    costs[family+'/execute'].append(row['execution'])
                    stats[family]+=1
                    stats['max_cpu']=max(stats['max_cpu'],price['cpu'])
                    stats['max_kib']=max(stats['max_kib'],price['kib'])
                    stats['misses']+=int(not ok)
        del fits,raw
    return units,{k:group_cost(v) for k,v in costs.items()},stats,inputs


def panel(rows):
    grades=[z[0] for z in rows]
    n=len(rows)
    count=sum(v.bit_count() for _,v,_ in rows)
    a=sum(t['first'] for t in grades if t['ok'])
    b=sum(t['tail'] for t in grades if t['ok'])
    return dict(failed=sum(not t['ok'] for t in grades),floor=sum(t['floor'] for t in grades),
                perfect=sum(t['ok'] and t['hits']==4096 for t in grades),
                met=sum(t['ok'] and 20*t['hits']>=19*4096 for t in grades),
                percent=count*100/(4096*n),iid=a*100/(2048*n),
                repeat=(count-a)*100/(2048*n),tail=b*100/(2048*n))


def pairs(prefix,names):
    family,b,_,n=prefix.split('/')
    if family=='main' and b!='density':
        for m in PRIME:
            for target in names-SKIP-{m}:
                yield m,target,False
            if n=='32':
                for target in ('block-center-cold','long-center-cold','role-cold','search-cold'):
                    yield m+'-cold',target,False
        for base in ('','guide-','block-'):
            yield base+'sham',base+'cut',False
            yield base+'cut','library',False
    if family=='late' and n=='32':
        for target in names-{'open'}:
            yield 'open',target,False
    if family=='receive':
        for target in ('local','delete','wrong'):
            yield 'intact',target,False
    if family=='service' and 'retain' in names:
        for target in names-{'retain'}:
            yield 'retain',target,False
            yield target,'retain',True


def paired(left,right,seconds=False):
    result=[]
    for a,b in zip(left,right,strict=True):
        if seconds:
            result.append((min(a[2],5)-min(b[2],5))/5)
        else:
            result.append(((a[1]&~b[1]).bit_count()-(b[1]&~a[1]).bit_count())/4096)
    mid=math.fsum(result)/len(result)
    return [result,100*mid,100*max(mid-WIDTH,-1),100*min(mid+WIDTH,1)]


def impact(left,right):
    # First arm relative to second. Loss and gain keep disjoint reading counts.
    harm=[(v[1]&~u[1]).bit_count() for u,v in zip(left,right,strict=True)]
    help_=[(u[1]&~v[1]).bit_count() for u,v in zip(left,right,strict=True)]
    net=[a-b for a,b in zip(harm,help_)]
    return dict(lost=sum(harm),gained=sum(help_),worst_net_loss=max(net),
                over_two=sum(n>4096*.02 for n in net),below_target=sum(a[1].bit_count()<.95*4096 for a in left))


def combine(raw,fees,stats):
    logs={}
    q={}
    quality={}
    times={}
    detail={}
    for key,series in sorted(raw.items()):
        family,b,k,n=key.split('/')
        start=RANGES[family]
        values={}
        for arm,data in series.items():
            check(sorted(data)==list(range(start,start+8)),key)
            rows=values[arm]=[v for g,v in sorted(data.items())]
            quality.setdefault(key,{})[arm]=panel(rows)
            q.setdefault(key,{})[arm]=[v.bit_count()/4096 for _,v,_ in rows]
            if family=='service':
                times.setdefault(key,{})[arm]=[p for _,_,p in rows]
        for first,second,tm in pairs(key,set(series)):
            name=key+('/seconds/' if tm else '/')+first+'/'+second
            check(name not in logs,'duplicate contrast')
            u,v=values[first],values[second]
            logs[name]=paired(u,v,tm)
            if not tm and (
                    (family=='service' and second in ('incremental','fresh','cache','erase','memo'))
                    or (family=='main' and first=='block-guided' and second in ('block-center','block-sham','single'))
                    or (family=='receive' and second=='local')
                    or (family=='late' and second in ('fresh','frozen'))):
                detail[name]=impact(u,v)
                if family=='service':
                    detail[name].update(cpu=math.fsum(x[2] for x in u),other_cpu=math.fsum(x[2] for x in v),
                         loss_over_one=sum(x<-.01 for x in logs[name][0]))
    check(len(logs)<=50000,'test allowance')
    summary=dict(costs=fees,total={k:stats[k] for k in RANGES},units=q,quality=quality,
        service_cpu=times,tests=len(logs),halfwidth=100*WIDTH,
        width_target=math.ceil(8*(WIDTH*16)**2),
        excludes_zero=sum(z[2]>0 or z[3]<0 for z in logs.values()))
    return summary,logs,detail


def run(root):
    rows,costs,stats,inputs=reconstruct(root)
    summary,logs,detail=combine(rows,costs,stats)
    for name,data in [('scores',summary),('contrasts',logs)]:
        compressed=(root/(name+'.json.gz')).read_bytes()
        raw=gzip.decompress(compressed)
        expected=json.loads(raw)
        check(raw==c.dump(expected),'canonical')
        check_near(data,expected,name)
        inputs[name]=c.sha(compressed)
    return dict(archives=len(inputs),evidence=c.sha(inputs),records=stats,cost_keys=len(costs),
                halfwidth=100*WIDTH,units=sum(map(len,summary['units'].values())),
                counts=Counter(k.split('/')[0] for k in logs),contrasts=len(logs),
                normalized_cost=sum('/seconds/' in k for k in logs),excludes_zero=summary['excludes_zero'],
                width_target=summary['width_target'],effects=detail)


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(c.dump(run(arg.parse_args().root)).decode())
