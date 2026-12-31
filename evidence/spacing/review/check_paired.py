"""Verify paired width decisions, numeric support and selected deployments."""
from collections import Counter,defaultdict
from pathlib import Path
from random import Random
import base64
import json
import lzma
import math
import sys

import numpy as np

if __package__:
    from . import check_width as w
else:
    import check_width as w

check=w.check
POLICIES=('uniform','runs','active')
PLANS=('base','repeat','library','single','random','anneal','pooled')
ARMS=PLANS+('oracle',)
CLOCKS=((16,16),(16,32),(32,32))


def read(root):
    folder=root/'paired'
    manifest=json.loads((folder/'manifest.json').read_bytes())
    packed=[]
    for i,tag in enumerate(manifest['pieces']):
        block=(folder/f'{i}.xz.b64').read_bytes()
        check(w.sha(block)==tag,'compressed chunk')
        packed.append(base64.b64decode(block))
    raw=lzma.decompress(b''.join(packed))
    rows=json.loads(raw)
    check(len(raw)==manifest['size'] and manifest['sha']==w.sha(raw) and raw==w.canonical(rows),
          'paired archive digest')
    names={f'{i:03}.{t}' for i in range(120) for t in ('infer','assess')}
    check(manifest['files']==len(names) and set(rows)==names,'archive coverage')
    return manifest['sha'],rows


def advance(r,duplicate):
    g=None
    result=[]
    for _ in range(16):
        keep=duplicate and g is not None and r.getrandbits(1)
        if not keep:
            g=r.randrange(18)
        result.append(2*g+r.getrandbits(1))
    return result


def legal(model,reference=False):
    kind,a=model
    check(kind in (w.KINDS if reference else ('Keep','Repeat','Touch','Fuse')),'law')
    if kind in w.KINDS[3:] or reference:
        check(all(type(v) is int for v in a) and sorted(a)==sorted(list(range(9))*2),'balance')
    else:
        check(a==[],'installed graph')
    return kind,a or list(range(9))*2


def identity(model):
    k,a=model
    if k in ('Keep','Flip'):
        return ('constant',)
    if k=='Repeat':
        return ('equal',)
    # Canonical names by first appearance in the flattened left,right pairs.
    color={}
    return k,tuple(color.setdefault(i,len(color)) for edge in a for i in divmod(edge,3))


def simulate(raw,words):
    # Evaluate all lines together. Keep each terminal packed integer at its own length.
    p=json.loads(raw)
    lengths=np.array(list(map(len,words)))
    batch=np.zeros((int(lengths.max()),len(words)),np.int64)
    for i,line in enumerate(words):
        batch[:len(line),i]=line
    cells=[np.full(len(words),v,dtype=np.int64) for v in p['initial']]
    out=np.zeros(len(words),np.int64)
    for t,input_row in enumerate(batch,1):
        v=[]
        new=cells.copy()
        for op,*args in p['nodes']:
            if op=='input':
                z=input_row
            elif op=='gather':
                z=np.take(args[1],v[args[0]])
            elif op=='read':
                z=cells[args[0]]
            elif op=='constant':
                z=args[0]
            elif op=='compare':
                z=v[args[0]]==v[args[1]]
            elif op=='select':
                z=np.where(*(v[a] for a in args))
            elif op=='combine':
                z=v[args[0]]+v[args[1]]
            elif op=='write':
                new[args[0]]=v[args[1]]
                z=None
            else:
                raise ValueError('unrecognized node')
            v.append(z)
        cells=new
        out[lengths==t]=v[p['out']][lengths==t]
    return out.tolist()


def predict(z,coef,sign):
    # Common denominator makes the half-tie tolerance exact.
    d=math.lcm(*(a.denominator for a in coef))
    a,b,c=[int(t*d) for t in coef]
    mul=2*10**9
    offset=(10**9+2)*d
    return [sign*((max(0,a*n+b*h+c*j)*mul+offset)//(d*mul)) for n,h,j in z]


def distances(codebook,design):
    counts=[row[2] for row in design[2:]]
    dmin,mass=None,0
    for code,n in codebook.items():
        d=sum((a-b)**2 for a,b in zip(code,counts,strict=True))
        if dmin is None or d<dmin:
            dmin,mass=d,n
        elif d==dmin:
            mass+=n
    check(mass>0,'empty numeric support')
    return dmin,-mass


def numeric(x,y,log,bill,buy):
    codes=w.scales(x,list(map(abs,y)))
    k=8 if buy else 64
    n=512 if buy else 2048
    check(len(codes)==log['codes'] and sum(codes.values())==log['scales'],'integer scale support')
    check(0<=log['accepted']<=2*k*(n-1) and log['states']==2*k*n and log['draws']==(0 if buy else 128),
          'search work')
    maxsize=2+2*k+log['draws']
    check(len(bytes.fromhex(log['table']))==32 and 2<=log['retained']<=maxsize and
          0<=log['exact']<=maxsize and bool(log['exact'])==(log['min']==0),'optimizer log')
    bill.update(states=log['states'],accepted_swaps=log['accepted'],calls=1,extra_draws=log['draws'])
    return codes


def order(forecast):
    values=np.asarray(forecast,dtype=np.int64)
    # Exact population variance numerator and independent floating variance.
    d=len(values)*(values**2).sum(0)-values.sum(0)**2
    exact=sorted(range(len(d)),key=lambda i:-int(d[i]))[:4]
    var=((values-values.mean(0))**2).sum(axis=0)/len(values)
    observed=sorted(range(len(d)),key=lambda i:-float(var[i]))[:4]
    check(d[exact].tolist()==d[observed].tolist(),'numerical rank reversal')
    return observed,exact


def purchases(row,spec,bill,ties):
    key,kind,p=row['key'],row['kind'],row['policy']
    x,y=row['x'],row['y']
    check(len(x)==len(y)==32 and x[:2]==[[0],[1]] and all(len(a)==16 for a in x[2:]),'line cap')
    measured=w.measurements(x,kind,spec[1])
    check(y==[w.value(z,spec[2],spec[3]) for z in measured] and all(type(t) is int for t in y),
          'oracle readings')
    check(w.bill(x)==row['bill'],'purchases')
    bill.update({k:v for k,v in w.bill(x).items() if k!='lengths'})
    r=Random(133000+key)
    start=8 if p=='active' else 32
    check(x[2:start]==[advance(r,p=='runs') for _ in range(start-2)],'fixed generator')
    check(len(row['buy'])==(32-start)//4,'buy steps')
    for n,entry in zip(range(start,32,4),row['buy'],strict=True):
        options=[advance(r,j>=64) for j in range(128)]
        check(w.sha(options)==entry['options'],'offer stream')
        support=numeric(x[:n],y[:n],entry,bill,True)
        forecasts=[]
        errors=[]
        for model in entry['models']:
            z=w.measurements(x[:n]+options,*legal(model))
            errors.append(distances(support,z[:n]))
            _,coef=w.fit(z[:n],y[:n])
            forecasts.append(predict(z[n:],coef,1 if sum(y[:n])>=0 else -1))
        check(2<=len(errors)<=12 and errors==sorted(errors) and errors[0][0]==entry['min'] and
              (len(errors)==2 or errors[-1][0]<=errors[0][0]+4),'visible proposal order')
        seen=sum(d==0 for d,m in errors)
        check(seen<=entry['exact'] and (len(errors)==12 or seen==entry['exact']),'near fits')
        check(w.sha(forecasts)==entry['forecast_table'],'forecast digest')
        rank,exact=order(forecasts)
        if rank!=exact:
            ties.append([key,kind,n,rank,exact])
        check(rank==entry['choice'] and [[f[j] for j in rank] for f in forecasts]==entry['forecast'],
              'active decisions')
        check([options[j] for j in rank]==x[n:n+4],'selected actions')
        bill['forecasts']+=128*len(forecasts)


def plans(row,bill):
    x,y=row['x'],row['y']
    for t in ('16','32'):
        m=row['plans'][t]
        n=int(t)
        log=row['checks'][t]
        support=numeric(x[:n],y[:n],log,bill,False)
        check(set(m)==set(PLANS) and m['base']==['Keep',[]] and m['repeat']==['Repeat',[]],
              'installed choices')
        check(m['single'][0]==('Touch','Fuse')[row['key']%2] and
              all(m[k][0] in w.KINDS[3:] for k in ('single','random','anneal')),'search laws')
        values={k:distances(support,w.measurements(x[:n],*legal(v))) for k,v in m.items()}
        check(log['selected']=={k:q[0] for k,q in values.items()} and log['min']==values['pooled'][0],
              'selected integer join counts')
        check(values['random']<=values['single'],'random minimum')
        for arm,labels in [('library',('base','repeat')),('pooled',('library','anneal','random'))]:
            best=min(labels,key=values.__getitem__)
            check(m[arm]==m[best],'support tie break')
        check(len({w.canonical(v) for v in m.values()})<=log['retained'],'visible candidates')


def deployment(row,grades,spec,bill,diagnostic):
    x,y=row['x'],row['y']
    q=w.goals(row['key'])
    truth=[w.value(z,spec[2],spec[3]) for z in w.measurements(q,spec[0],spec[1])]
    check(grades['target']==w.sha(truth) and set(grades['scores'])=={'16','32'},'goal target')
    signature=identity(spec[:2])
    features={}
    fits={}
    summary={}
    for t in ('16','32'):
        check(set(grades['scores'][t])==set(ARMS),'arm coverage')
    for label in ARMS:
        counts=[]
        equal=[]
        for lock,n in CLOCKS:
            t=str(lock)
            m=spec[:2] if label=='oracle' else row['plans'][t][label]
            k,a=legal(m,label=='oracle')
            equal.append(int(identity(m)==signature))
            raw=w.assemble(k,a)
            header=grades['scores'][t][label]
            check(header['sha']==w.sha(raw) and header['bytes']==len(raw) and
                  set(header['fit'])==({'16','32'} if lock==16 else {'32'}),'frozen bytes')
            if raw not in features:
                z=w.measurements(x+q,k,a)
                check(simulate(raw,x+q)==[h+64*b+4096*j for h,b,j in z],'terminal graph')
                features[raw]=z
                diagnostic['graphs']+=1
            z=features[raw]
            result=header['fit'][str(n)]
            if (raw,n) not in fits:
                rank,coef=w.fit(z[:n],y[:n])
                s=1 if sum(y[:n])>=0 else -1
                pred=predict(z,coef,s)
                fits[raw,n]=([float(a)*s for a in coef],dict(pred=w.sha(pred[32:]),rank=rank,
                                  bill=w.score(pred[:n],y[:n]),q=w.score(pred[32:],truth)))
            target,expected=fits[raw,n]
            err=max(abs(v-z0) for v,z0 in zip(result['w'],target,strict=True))
            diagnostic['max_error']=max(diagnostic['max_error'],err)
            check(err<1e-9 and {k:v for k,v in result.items() if k!='w'}==expected,
                  f'fit {row["key"]} {row["kind"]} {label} {lock} {n}')
            counts.append(expected)
            bill['fits']+=1
        summary[label]=dict(q=[v['q'] for v in counts],full=[int(v['rank']==3) for v in counts],
                            changed=int(counts[0]['pred']!=counts[1]['pred']),equal=equal,
                            solved=[int(v['q'][0]>=116) for v in counts],
                            perfect=[int(v['bill'][1]==n) for v,(_,n) in zip(counts,CLOCKS)])
    summary['numeric']=[[row['checks'][s][k] for k in ('scales','codes','min')] for s in ('16','32')]
    return summary


def run(root):
    tag,allrows=read(root)
    bills=Counter()
    by=defaultdict(list)
    ties=[]
    diagnostic=Counter()
    keys=[(g,k,p) for g in range(61200,61208) for p in POLICIES for k in w.KINDS]
    for j,(g,k,p) in enumerate(keys):
        pair=[]
        for phase,meter in [('infer','search'),('assess','judge')]:
            rec=allrows[f'{j:03}.{phase}']
            check(rec['ix']==[g,k,p] and rec['sha']==w.sha(rec['record']),'record provenance')
            check(min(rec['time'])>=0 and rec['peak']>0,'measurements')
            for resource,v in zip(('cpu','wall'),rec['time'],strict=True):
                bills[meter+'_'+resource]+=v
            name=meter+'_maxrss_kib'
            bills[name]=max(bills[name],rec['peak'])
            pair.append(rec['record'])
        row,grades=pair
        check((row['key'],row['kind'],row['policy'])==(g,k,p),'condition')
        spec=w.font(g,k)
        purchases(row,spec,bills,ties)
        plans(row,bills)
        by[p,k].append(deployment(row,grades,spec,bills,diagnostic))
    scores={}
    comparisons=0
    for p in POLICIES:
        scores[p]={}
        for k in w.KINDS:
            samples=by[p,k]
            out={}
            for label in ARMS:
                out[label]={field:np.add.reduce([d[label][field] for d in samples]).tolist()
                            for field in samples[0][label]}
            for label in ARMS:
                if label!='pooled':
                    out[label]['pooled_difference_pp']=[100*(a[0]-b[0])/1024 for a,b in
                                zip(out['pooled']['q'],out[label]['q'],strict=True)]
                    comparisons+=3
            out['numeric']=[d['numeric'] for d in samples]
            scores[p][k]=out
    common=2*math.log(2*comparisons/.05)
    report=dict(bill=dict(bills),scores=scores,contrasts=comparisons,half_pp=100*math.sqrt(common/8),
                planning_at_four_lines=math.ceil(common*32**2))
    check(w.canonical(report)+b'\n'==(root/'report.json').read_bytes(),'summary reproduction')
    return dict(archive=tag,report=w.sha(report),conditions=len(keys),work=dict(bills),details=diagnostic,
                batches=sum(len(v['record']['buy']) for k,v in allrows.items() if k.endswith('infer')),
                adjusted_tie_order=ties,tie_set_changes=sum(set(i)!=set(j) for _,_,_,i,j in ties),
                pooled={p:{k:[v[0] for v in scores[p][k]['pooled']['q']] for k in w.KINDS} for p in POLICIES})


if __name__=='__main__':
    print(w.canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('spacing'))).decode())
