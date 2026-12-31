"""Trace the paired table back to raw masks, costs and signed differences."""
import argparse
from collections import defaultdict,Counter
from itertools import combinations,product
import math
from pathlib import Path
import gzip
import json
from intensity.review import intensity_math as m
if __package__:
    from . import early_read as early
else:
    import early_read as early

check=m.check
N=8
RAD=math.sqrt(math.log(2*50000/.05)/4)
FIRST=611300
TIMES=(0,1,2,4,8,16,32)
SIMPLE=('fit','rival','refine')
FULL=SIMPLE+('learn','scale','joint','veto')
CLASSES=('retain','erase','cache','cold','single','incremental')
PAIRS=(('live','shift'),('live','short'),('live','repeat'),('long','live'),
       ('long','long-shift'),('long','long-repeat'))
SPECIAL=(('joint','seed'),('joint','joint-loss'),('joint','live'),('sham','cut'),
         ('cut','best'),('short','initial'),('long','long-repeat'),('long','long-shift'))


def read(root,label):
    raw=gzip.decompress((root/(label+'.json.gz')).read_bytes())
    fields=json.loads(raw)
    # Serialized integer deadline keys sort numerically before JSON conversion.
    def recover(obj):
        return {int(k) if k.isdigit() else k:v for k,v in obj.items()}
    check(raw==m.canonical(json.loads(raw,object_hook=recover)),'canonical archive')
    return fields


def require_equal(label,a,b):
    check(a==b and m.canonical(a)==m.canonical(b),label)


def group(*labels):
    return '/'.join(map(str,labels))


def percent(values):
    check(len(values)==8,'one score per group')
    return 100*(math.fsum(values)/8)


def total(v):
    v=list(v)
    for r in v:
        m.fee(r)
    return dict(n=len(v),cpu=math.fsum(t['cpu'] for t in v),wall=math.fsum(t['wall'] for t in v),
                maximum=max(t['cpu'] for t in v),kib=max(t['kib'] for t in v))


def make_mask(row):
    f=bytes.fromhex(row['mask'])
    check(len(f)==256 and int.from_bytes(f,'big').bit_count()==row['hits'],'mask popcount')
    return f


def rating(t,arm,row,n):
    mask=make_mask(row)
    check(row['first']==int.from_bytes(mask[:128],'big').bit_count() and
          row['tail']==int.from_bytes(mask[1::2],'big').bit_count(),'mask slices')
    check(row['artifact']==arm['sha']==m.sha(arm['raw'].encode()) and
          row['prefix']==m.sha([t['x'][:n],t['y'][:n]]),'deployment')
    eligible=m.fee(m.bill(arm['cost'],row['fee'])) and t['ok']
    q=(row['hits']/2048) if eligible else 0.
    check(row['q']==q and row['ok']==eligible,'cost gate')
    return q


def purchased(root,buyer,first):
    orders=m.load(root,'buy-'+buyer,first)
    for t in orders:
        check(t['sha']==m.sha([t['x'],t['y']]) and t['ok']==m.fee(t['cost']),'tape')
    return orders


def measure(root,buyer,label,first,orders,table,counters,costs):
    products=m.load(root,label,first)
    grades=m.load(root,'grade-'+label,first)
    costs[label+'/judge']=total(x['cost'] for x in grades)
    bills=[]
    for t,p,r in zip(orders,products,grades,strict=True):
        check(t['sha']==p['sha']==r['sha'],'link')
        if first==FIRST:
            check(set(p['logs'])=={'16','32'},'budgets')
            for n in (16,32):
                meta=p['logs'][str(n)]
                bills.append(meta['all'])
                check(meta['prefix']==m.sha([t['x'][:n],t['y'][:n]]),'fit lock')
        roster={**p['arms'],**r.get('extras',{})}
        check(set(roster)==set(r['arms']),'program coverage')
        for arm,marks in r['arms'].items():
            if buyer=='recipient':
                method=label+'-'+arm
                dates={12}
            elif buyer=='delay':
                method=arm
                dates={16,32} if arm=='frozen' else {32}
            else:
                method='veto-'+arm if label.startswith('veto-') and arm.startswith('shift') else arm
                dates={32} if arm.endswith('-cold') else {16,32}
            check(set(marks)==set(map(str,dates)),'missing decision')
            for n in dates:
                record=marks[str(n)]
                value=rating(t,roster[arm],record,n)
                a=table[group(buyer,t['k'],n)].setdefault(method,[])
                check(len(a)==t['g']-first,'group index')
                a.append(value)
                counters[label]+=1
                counters['graded']+=1
                counters['failed']+=int(not record['ok'])
        if label.startswith('learn-'):
            for suffix in ('','-cold'):
                name='live'+suffix
                check(roster[name]['raw']==roster['restore'+suffix]['raw'],'restoration')
                for n,live in r['arms'][name].items():
                    for other in ('sham','restore'):
                        current=r['arms'][other+suffix][n]
                        check(all(current[k]==live[k] for k in ('feature','prediction','mask')),
                              'sham parity')
    if bills:
        costs[label+'/run']=total(bills)
    if label.startswith('learn-'):
        again=m.load(root,'replay-'+buyer)
        costs[buyer+'/audit']=total(x['cost'] for x in again)
        for p,v in zip(products,again,strict=True):
            check(v['sha']==p['sha'] and v['actions']==0,'replay')
            for n,arm in (('16','live'),('32','live-cold')):
                check(p['arms'][arm]['sha']==v['log'][n]['sha'],'identity')


def upper(a,b):
    return list(map(max,a,b))


def main_table(root):
    table=defaultdict(dict)
    counts=Counter()
    costs={}
    selection={}
    for buyer in m.BUYERS:
        orders=purchased(root,buyer,FIRST)
        replay=m.load(root,'play-'+buyer)
        check(all(i['sha']==j['sha'] and j['actions']==0 for i,j in zip(orders,replay,strict=True)),
              'purchase replay')
        costs[buyer+'/acquire']=total(t['cost'] for t in orders)
        costs[buyer+'/play']=total(t['cost'] for t in replay)
        for stage in FULL if buyer in early.BUY else SIMPLE:
            measure(root,buyer,stage+'-'+buyer,FIRST,orders,table,counts,costs)
        if buyer in early.BUY:
            for k,n in product(m.LAW,(16,32)):
                key=group(buyer,k,n)
                fields=table[key]
                fields['audit']=fields['live']
                if n==32:
                    fields['audit-cold']=fields['live-cold']
                fields['pair-ceiling']=upper(fields['seed'],fields['joint'])
                selection[key]=dict(oracle=percent(fields['pair-ceiling']),
                                    fixed=percent(fields['sse']),learned=percent(fields['true']))
    for buyer,first,labels in [('recipient',611400,('recipient','bind','accept')),('delay',611500,('delay',))]:
        orders=purchased(root,buyer,first)
        for label in labels:
            measure(root,buyer,label,first,orders,table,counts,costs)
    for law in m.LAW:
        key=group('recipient',law,12)
        fields=table[key]
        for sender in ('recipient-','bind-'):
            check(fields[sender+'transfer']==fields[sender+'restore'],'restoration')
        selection[key]=dict(oracle=percent(upper(fields['bind-transfer'],fields['bind-delete'])),
                            fixed=percent(fields['accept-transfer-sse']),learned=percent(fields['accept-transfer-true']))
        later=table[group('delay',law,32)]
        check(later['update']==later['restore'],'late restoration')
    return table,counts,costs,selection


def crossing(series):
    arrivals=[]
    lost=[]
    beyond=0
    for i in range(N):
        passed=[n for n in TIMES if series[n][i]>=.9]
        hit=passed[0] if passed else None
        arrivals.append(hit)
        lost.append(bool(passed and 32 not in passed))
        beyond+=int(bool(passed) and any(n>hit and n not in passed for n in TIMES))
    capped=18*sum(32 if i is None else i for i in arrivals)/N
    entry=dict(first=arrivals,solved=N-arrivals.count(None),mean_capped=capped,final=percent(series[32]))
    note=[arrivals.count(None),arrivals.count(32),sum(lost),beyond]
    return entry,note


def learning(root,buyer,table,count,notes):
    orders=purchased(root,buyer,FIRST)
    launches=m.load(root,'early-'+buyer)
    grades=m.load(root,'grade-early-'+buyer)
    for t,z,r in zip(orders,launches,grades,strict=True):
        check(t['sha']==z['sha']==r['sha'],'early')
        for n in early.POINTS:
            p=z['windows'][str(n)]
            for name,program in p['arms'].items():
                row=r['windows'][str(n)][name]
                rating(t,program,row,n)
                count['early']+=1
                count['early_failed']+=int(not row['ok'])
    curves={}
    for law in m.LAW:
        rows=[r for r in grades if r['k']==law]
        for name in early.PRIORS:
            path=group(buyer,law,name)
            series={0:[r['zero']/2048 for r in rows]}
            for n in early.POINTS:
                prior='live' if n<4 else name
                series[n]=[r['windows'][str(n)][prior]['q'] for r in rows]
            for n in (16,32):
                series[n]=table[group(buyer,law,n)][name]
            fresh=series.copy()
            fresh[32]=table[group(buyer,law,32)][name+'-cold']
            frozen,one=crossing(series)
            final,two=crossing(fresh)
            notes[path]=dict(frozen=one,fresh=two)
            curves[path]=dict(orders={str(n):v for n,v in series.items()},
                              averages={str(n):percent(v) for n,v in series.items()},
                              primitives={str(j):series[j//18] for j in TIMES[:-1]},
                              cross=dict(frozen=frozen,fresh=final))
    return curves


def service(root,buyer,count):
    orders=purchased(root,buyer,FIRST)
    work=m.load(root,'work-'+buyer)
    grades=m.load(root,'grade-work-'+buyer)
    results={}
    for tag,schedule in (('multi',(4,8,16,32)),('final',(32,))):
        names=CLASSES if tag=='multi' else (*CLASSES,'refined')
        for law in m.LAW:
            pool=[(t,p,r) for t,p,r in zip(orders,work,grades,strict=True) if t['k']==law]
            fields={}
            for method in names:
                final=[]
                q={str(n):[] for n in schedule}
                peak=0
                for t,p,r in pool:
                    check(t['sha']==p['sha']==r['sha'] and
                          set(names)==set(p[tag])==set(r[tag]),'client')
                    v=p[tag][method]
                    charge=v['setup']
                    valid=True
                    for n,z,a in zip(schedule,v['rows'],r[tag][method],strict=True):
                        check(n==z['n']==a['n'] and z['read']==m.sha([t['x'][:n],t['y'][:n]]) and
                              z['graph']['sha']==a['sha']==m.sha(z['graph']['raw'].encode()),'client link')
                        charge=m.bill(charge,z['cost'])
                        peak=max(peak,z['kept'])
                        valid=valid and m.fee(charge) and z['kept']<=8388608
                        check(z['ok']==valid and z['cumulative']==charge,'client bill')
                        make_mask(a)
                        check(a['q']==(a['hits']/2048 if valid else 0.),'client quality')
                        q[str(n)].append(a['q'])
                        count['requests']+=1
                        count['service_failed']+=int(not valid)
                    final.append(charge)
                fields[method]=dict(cost=total(final),cpu=[c['cpu'] for c in final],
                                    quality=q,peak=peak,missed=sum(s<.9 for vs in q.values() for s in vs))
            results[group(buyer,law,tag)]=fields
    return results


def grid(units,curves,client):
    """Rebuild the family using labels as treatment and comparator identifiers."""
    for key,cell in units.items():
        buyer,law,cap=key.split('/')
        if buyer in early.BUY:
            valid=set(cell)-{'audit','audit-cold','pair-ceiling'}
            for primary in ('true','joint','live'):
                for other in valid-{primary}:
                    yield group('main',key,primary,other),cell[primary],cell[other]
            for other in valid:
                yield group('upper',key,other),cell['pair-ceiling'],cell[other]
            more=(('live-cold','live'),('consensus-cold','live-cold')) if cap=='32' else ()
            for a,b in (*SPECIAL,*more):
                yield group('diagnostic',key,a,b),cell[a],cell[b]
        if buyer=='recipient':
            for name in ('recipient-transfer','bind-transfer','accept-transfer-true'):
                for other in set(cell)-{name}:
                    yield group('reuse',key,name,other),cell[name],cell[other]
            for which,deletion,wrong in [('bind','bind-delete','bind-mislead'),
                                         ('recipient','recipient-delete','recipient-mislead'),
                                         ('select','bind-delete','accept-mislead-true')]:
                yield group('harm',key,which),cell[deletion],cell[wrong]
        if buyer=='delay' and cap=='32':
            for name in set(cell)-{'update'}:
                yield group('revision',key,'update',name),cell['update'],cell[name]
    for first,second in combinations(('uniform','pulse','feedback','design'),2):
        for law,n in product(m.LAW,(16,32)):
            a,b=[units[group(k,law,n)] for k in (first,second)]
            for method in (a.keys()&b.keys())-{'audit','audit-cold'}:
                yield group('buyers',law,n,first,second,method),a[method],b[method]
    for b,k,j in product(early.BUY,m.LAW,TIMES):
        score={name:curves[group(b,k,name)]['orders'] for name in early.PRIORS}
        for arm,values in score.items():
            yield group('learning',b,k,j,arm,'own'),values[str(j)],values['0']
            if arm!='initial':
                yield group('learning',b,k,j,arm,'prior'),values[str(j)],score['initial'][str(j)]
        for a,v in PAIRS:
            yield group('learning',b,k,j,a,v),score[a][str(j)],score[v][str(j)]
    for key,c in client.items():
        keep=c['retain']
        for name in set(c)-{'retain'}:
            rec=c[name]
            # Compare Retain cost against 80% of the alternative on the 5 s cap.
            yield (group('cpu',key,name),[.8*min(t,5.)/5 for t in rec['cpu']],
                   [min(t,5.)/5 for t in keep['cpu']])
            for n,v in keep['quality'].items():
                yield group('quality',key,name,n),v,rec['quality'][n]


def effect(a,b):
    check(len(a)==len(b)==N and all(0<=v<=1 for v in (*a,*b)),'paired scope')
    line=[left-right for left,right in zip(a,b)]
    center=math.fsum(line)/N
    return [line,center*100,max(-100,100*(center-RAD)),min(100,100*(center+RAD))]


def contrasts(entries,stored):
    labels=set()
    hist=Counter()
    law=Counter()
    indicators=Counter()
    for label,left,right in entries:
        check(label not in labels and label in stored,('registry',label))
        labels.add(label)
        trial=effect(left,right)
        require_equal(label,trial,stored[label])
        hist[label.split('/')[0]]+=1
        indicators['strictly_positive']+=int(trial[2]>0)
        indicators['strictly_negative']+=int(trial[3]<0)
        indicators['zero_vector']+=int(not any(trial[0]))
        indicators['full_width']+=int(trial[2:]==[-100,100])
        line=tuple(trial[0])
        law[min(line,tuple(-x for x in line))]+=1
    check(labels==set(stored) and len(labels)<=50000,'contrast coverage')
    indicators['distinct_up_to_sign']=len(law)
    return dict(coverage=hist,flags=indicators,radius=RAD,seal=m.sha(stored))


def fresh_limit(table):
    out={}
    for b,k in product(early.BUY,m.LAW[-2:]):
        cell=table[group(b,k,32)]
        for suffix,stage in (('','frozen'),('-cold','fresh')):
            p=upper(cell['seed'+suffix],cell['joint'+suffix])
            out[group(b,k,stage)]=[int(sum(v)*2048) for v in
                                   (p,cell['true'+suffix],cell['sse'+suffix],cell['consensus-cold'])]
    return out



def selector(root,buyer):
    pool=m.load(root,'joint-'+buyer)
    releases=m.load(root,'veto-'+buyer)
    i=0
    for fixed,act in zip(pool,releases,strict=True):
        check(fixed['sha']==act['sha'],'decision history')
        for n,tail in (('16',''),('32','-cold')):
            row=act['logs'][n]
            d=row['details']
            check(row['prefix']==fixed['logs'][n]['prefix'],'decision prefix')
            left,right=[fixed['arms'][key+tail] for key in ('seed','joint')]
            charge=m.bill(left['cost'],right['cost'],row['choice'],row['load'])
            check(left['sp']==d['left'] and right['sp']==d['right'],'pair boundary')
            check(set(d['scores'])=={'true','sse','shift'},'selector')
            for name,value in d['scores'].items():
                z=act['arms'][name+tail]
                pick=right if value<0 else left
                check(z['sp']==pick['sp'] and z['raw']==pick['raw'] and
                      z['cost']==m.bill(charge,z['compile']),'selected release')
                i+=1
    return i


def losses(curves,units):
    changed={}
    for label,p in curves.items():
        b,k,method=label.split('/')
        endpoint=units[group(b,k,32)][method+'-cold']
        for i,point in enumerate(p['cross']['fresh']['first']):
            if point is not None and endpoint[i]<.9:
                changed[label+'-g'+str(FIRST+i)]=[point,int(p['orders'][str(point)][i]*2048),
                                                   int(endpoint[i]*2048)]
    return changed

def run(root):
    published=read(root,'scores')
    raw=read(root,'contrasts')
    units,counts,costs,selection=main_table(root)
    curves={}
    client={}
    reasons={}
    selection_links=0
    for b in early.BUY:
        selection_links+=selector(root,b)
        curves.update(learning(root,b,units,counts,reasons))
        client.update(service(root,b,counts))
    verified=contrasts(grid(units,curves,client),raw)
    quality={k:{name:percent(x) for name,x in cell.items()} for k,cell in units.items()}
    expected=dict(units=units,quality=quality,costs=costs,count=counts,selection=selection,
                  curves=curves,service=client,comparisons=len(raw),
                  positive=verified['flags']['strictly_positive'])
    check(set(expected)==set(published),'scores roster')
    for key,row in expected.items():
        require_equal(key,row,published[key])
    summary={}
    for variant in ('frozen','fresh'):
        rows=list(zip(*(v[variant] for v in reasons.values())))
        summary[variant]=[sum(v) for v in rows]
    details={name:data for name,data in reasons.items() if name.split('/')[-1] in ('live','long')}
    return dict(scores=m.sha(gzip.decompress((root/'scores.json.gz').read_bytes())),contrasts=verified,counts=counts,
                censored=summary,selected_crossings=details,at32=fresh_limit(units),
                lost=losses(curves,units),selector_links=selection_links,
                workload=dict(streams=len(client),missed=sum(z['missed'] for cells in client.values()
                               for z in cells.values()),windows=len(curves)*8),
                pairs=len(raw),rows=sum(len(v) for v in units.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    print(m.canonical(run(args.root)).decode())
