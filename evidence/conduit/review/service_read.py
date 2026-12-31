"""Independent receipts for the Uniform stream service, with fresh generation replay."""
from collections import Counter,defaultdict
from pathlib import Path
from itertools import permutations
from functools import lru_cache
import ctypes as ct
import argparse
import gzip
import json
import numpy as np
from conduit.review import certificates as proof,conduit_math as c,conduit_counts as counts
from conduit.review import guide_read as guide,conduit_pilot_read as pilot

ROOT=Path('conduit')
CACHE=Path('work/.cache/conduit')
STEPS=(4,8,16,32)
SHORT=('retain','cache','erase')
HEAVY=('fresh','memo','final')
REQUESTS={k:STEPS for k in (*SHORT,'fresh','memo','incremental')}
REQUESTS.update(final=(32,),early=(0,1,2))
ISSUE=('raw','sha','spec','nodes','cells','bytes','charge')
PAIRS=[v for v in permutations(range(6)) if all(v[k]!=k and v[v[k]]==k for k in range(6))]
check=c.check
DYN=c.LAWS[-2:]


def parameters():
    raw=gzip.decompress((ROOT/'deletion.json.gz').read_bytes())
    logs=json.loads(raw)
    check(raw==c.dump(logs) and [r['g'] for r in logs]==list(range(692200,692208)),'groups')
    weights={}
    for row in logs:
        g=row['g']
        data=json.loads((CACHE/'deletion'/str(g)/'1000.json').read_bytes())
        theta=[np.array(v) for v in data['src']['true'][0]]
        check(data['n']==1000 and data['g']==g and
              guide.fc.digest(*theta)==row['snapshots']['1000']['true'],'prior')
        weights[g]=theta
    return weights


def prepare(x,y,delayed):
    # Unlike the Design certificate schedule, use all reset responses
    # to infer timing. No assumption about the third order's first frame.
    accepted=[]
    rejected=[]
    for a,b in zip(x,y):
        for j,(bits,value) in enumerate(zip(proof.windows(a,delayed),b)):
            if delayed and not j:
                continue
            if value!=y[0][0]:
                accepted.append(bits)
            elif proof.size(bits,delayed) and proof.union(bits).bit_count()>=5:
                rejected.append(bits)
    cnt=Counter(queries=len(x),negatives=len(rejected),mode=1+int(delayed))
    spare=c.FULL
    prior=now=0
    proven=[]
    candidates=[]
    while spare:
        allowed=proof.pack(c.FULL^now,c.FULL^prior)
        pool=[]
        for original in accepted+[proof.pack(spare if delayed else 0,spare)]:
            bits=original&allowed
            volume=proof.size(bits,delayed)
            if not proof.union(bits)&~spare and 0<volume<=32768:
                pool.append((volume,bits))
        cnt['groups']+=len(pool)
        candidates=[]
        for volume,bits in sorted(pool,key=lambda z:z[0]):
            if len(candidates)>1 and volume>max(800,8*len(candidates)):
                break
            remain=proof.screened(bits,delayed,rejected,cnt)
            if len(remain) and (not len(candidates) or len(remain)<len(candidates)):
                candidates=remain.tolist()
            if len(candidates)==1:
                break
        if len(candidates)!=1:
            break
        pair=candidates[0]
        proven.append(pair)
        before,after=proof.parts(pair)
        prior|=before
        now|=after
        spare&=~(before|after)
        candidates=[]
    support=spare
    if candidates:
        support=0
        for z in candidates:
            support|=proof.union(z)
    cnt.update(nroutes=len(proven),unresolved=len(candidates),candidate_bits=support.bit_count())
    return proven,candidates,cnt


@lru_cache(None)
def binding(lib):
    native=ct.CDLL(str(lib.resolve())).service_bank
    i=ct.c_int
    p=ct.POINTER(i)
    q=ct.POINTER(ct.c_uint64)
    native.argtypes=[i,i,p,p,p,i,q,i,q,p,p]
    native.restype=i
    return native


def mistakes(p,mode,x,y):
    out=guide.play(p,mode,x)
    return int((out^y).bit_count())


def generate(lib,x,y,m):
    proofset,opts,w=prepare(x,y,m==2)
    check(w['mode']==m and len(proofset)<=6 and len(PAIRS)==15,'layout')
    outputs=(ct.c_int*(31*64))()
    work=(ct.c_int*3)()
    to32=lambda a:(ct.c_int*np.size(a))(*np.ravel(a))
    to64=lambda a:(ct.c_uint64*len(a))(*a)
    status=binding(lib)(len(x),m,to32(x),to32(y),to32(PAIRS),len(proofset),
                        to64(proofset),len(opts),to64(opts),outputs,work)
    check(not status,'rebuild')
    board=np.asarray(outputs).reshape(64,31)
    offers=board[:,:30].tolist()
    misses=board[:,30].tolist()
    planes=guide.bitplane(x)
    ybits=guide.pack(np.array(y)^y[0][0])
    for p,e in zip(offers,misses):
        check(sorted(p)==list(range(30)) and mistakes(p,m,planes,ybits)==e,'cold model')
    meter={key:w[key] for key in ('mode','queries','negatives','groups','decoded','filterchecks',
            'candidate_bits','nroutes','unresolved','probe_options','probe_rows','probes','scouts')}
    meter.update(proved=[list(proof.parts(w)) for w in proofset],singles=30,synthetic_votes=64*1024,
                 steps=work[0],accepted=work[1],improved=work[2],restarts=64,errors=min(misses),
                 evals=64+work[0],picks=64*misses.count(min(misses)))
    return offers,misses,meter


def encode_mass(spec):
    # Reconstruct shared nodes, independent of the serialized operation list.
    ops=[]
    cells=[]
    slots={}
    def build(name,*args):
        key=(name,)+args
        if name=='write' or key not in slots:
            slots[key]=len(ops)
            ops.append(key)
        return slots[key]
    def cell():
        cells.append(0)
        return len(cells)-1
    def latch(test,v):
        j=cell()
        last=build('read',j)
        build('write',j,build('select',test,v,last))
        return last
    timer=build('read',cell())
    build('write',0,build('gather',timer,(1,2,0)))
    end=build('compare',timer,build('constant',2))
    pulse=build('input')
    off=build("constant",0)
    chunks=[latch(build("compare",timer,build("constant",i)),pulse) for i in (0,1)]+[pulse]
    left,right,threshold=spec[1]
    def count(weights):
        splits=[]
        for i,cellid in enumerate(chunks):
            table=[0]
            for w in weights[10*i:10*i+10]:
                table=table+[a+w for a in table]
            splits.append(build('gather',cellid,tuple(table)))
        return build('combine',splits[0],build('combine',splits[1],splits[2]))
    width=sum(right)+1
    active=count(right)
    if sum(left):
        previous=latch(end,count([item*width for item in left]))
        active=build('combine',previous,active)
    table=tuple(int(k>=t) for t in threshold for k in range(width))
    output=build('gather',active,table)
    return c.dump(dict(nodes=ops,out=output,initial=cells)).decode()


def issue(spec):
    raw=encode_mass(spec) if spec[0]==4 else guide.canonical(spec)
    model=json.loads(raw)
    charge=sum(1+(len(z[2]) if z[0]=='gather' else 0) for z in model['nodes'])
    return dict(spec=spec,raw=raw,sha=c.sha(raw.encode()),nodes=len(model['nodes']),
                cells=len(model['initial']),bytes=len(raw),charge=charge)


def incremental(x,y,old):
    # Re-derive from all eligible words instead of the stored running sums.
    masks=np.asarray(x)
    normalized=np.asarray(y)^y[0][0]
    live=0
    for j in range(30):
        if np.array_equal((masks>>j)&1,normalized):
            live|=1<<j
    instant=bool(normalized[:,0].any())
    lowest=int(live&-live).bit_length()-1
    status=[int(bool(live)),lowest if live else int(instant)]
    if live:
        spec=[0,[lowest]]
    elif instant:
        spec=[4,[[0]*30,[1]*30,[14]]]
    else:
        spec=[4,[[2]*30,[3]*30,list(counts.contour(5))]]
    result=issue(spec)
    hit=(old.get('status')==status)
    if hit:
        check(result==old['issue'],'reuse equivalence')
    return result,dict(mask=live,instant=instant,status=status,n=len(x),issue=result),dict(cached=hit)


def retained(offers,errors,scores):
    answer=[]
    for index in sorted(range(len(offers)),key=lambda i:(errors[i],-scores[i])):
        if offers[index] not in answer:
            answer.append(offers[index])
            if len(answer)==8:
                break
    return answer


def choose(method,x,y,old,params,lib,banks,stats):
    n=len(x)
    if method=='early':
        chosen=guide.fc.single(x,y) if n else 0
        check(chosen is not None,'exact opening')
        return issue([0,[chosen]]),{},{}
    if method=='incremental':
        return incremental(x,y,old)
    old_spec=old['issue']['spec'] if 'issue' in old else None
    if method=='memo' and old_spec:
        normalized=c.feature(old_spec,x)^y[0][0]
        if np.array_equal(normalized,y):
            stats['memo_hits']+=1
            stats['memo_dynamic']+=int(old_spec[0]>0)
            return old['issue'],old,dict(cached=True)
        stats['memo_failed']+=1
    single=guide.fc.single(x,y)
    if single is not None:
        program=issue([0,[single]])
        info=dict(work=dict(error=0,singles=30),chosen=dict(index=0,error=0),
                  offers=c.sha([[single]]))
        return program,dict(issue=program) if method=='memo' else {},info
    mode=2 if all(v[0]==y[0][0] for v in y) else 1
    if method in SHORT and n>4:
        cached=old.get('keep',[]) if mode==old.get('mode') else []
        if old and not cached:
            stats['timing_conflict']+=1
        gen=np.random.Generator(np.random.PCG64([68512,n]))
        offers=cached+[gen.permutation(30).tolist() for _ in range(8)]
        planes=guide.bitplane(x)
        normalized=guide.pack(np.asarray(y)^y[0][0])
        losses=[mistakes(p,mode,planes,normalized) for p in offers]
        work=dict(fresh=8,retained=len(cached))
    else:
        if n not in banks:
            banks[n]=generate(lib,x,y,mode)
            stats['distinct_bank']+=1
            stats['distinct_tried']+=banks[n][2]['evals']
        offers,losses,work=banks[n]
        stats['requested_bank']+=1
        stats['requested_tried']+=work['evals']
    predicted,s,a=guide.transform(x,y,params,'guided')
    check(mode==predicted,'inferred timing')
    scored=[guide.reward(p,mode,s,a) for p in offers]
    values,swaps=zip(*scored)
    i=min(range(len(offers)),key=lambda j:(losses[j],-values[j]))
    winner=dict(index=i,error=losses[i],target=swaps[i],ranking=guide.fc.digest(values),
                value=values[i],weights=guide.fc.digest(s,a),prior=guide.fc.digest(*params))
    decision=issue([mode,offers[i]])
    if method=='memo' and losses[i]==0:
        saved=dict(issue=decision)
    elif method in ('retain','cache'):
        scores=values if method=='retain' else np.zeros(len(offers))
        saved=dict(mode=mode,keep=retained(offers,losses,scores))
    else:
        saved={}
    return decision,saved,dict(chosen=winner,offers=c.sha(offers),work=work)


def calls(t,row,params,lib,stats):
    check(row['sha']==t['sha'] and set(row['methods'])==set(REQUESTS),'units')
    banks={}
    for method,events in row['methods'].items():
        check(set(map(int,events))==set(REQUESTS[method]),'schedule')
        saved={}
        charge=[row['load']] if method not in ('early','incremental') else []
        for n in REQUESTS[method]:
            z=events[str(n)]
            x,y=t['x'][:n],t['y'][:n]
            check(z['prefix']==c.sha([x,y]) and z['pre']==c.sha(saved),'prefix or memory')
            result,saved,detail=choose(method,x,y,saved,params,lib,banks,stats)
            check({k:z[k] for k in ISSUE}==result,('issue',method,n))
            check(c.dump(detail)==c.dump(z['detail']),('decision',method,n))
            check(z['post']==c.sha(saved) and z['storage']==len(c.dump(saved)),('stored state',method,n))
            charge.append(z['build'])
            check(z['cost']==c.total(*charge),'build ledger')
            stats['choices']+=1
            if 'keep' in saved:
                check(1<=len(saved['keep'])<=8 and len(set(map(tuple,saved['keep'])))==
                      len(saved['keep']),'memory slots')
        if method=='final':
            now=events['32']
            ref=row['methods']['fresh']['32']
            check(all(now[k]==ref[k] for k in (*ISSUE,'detail','prefix')),'full rebuild equality')
    return banks


def checking(t,methods,report,stats):
    check(report['sha']==t['sha'] and set(report['arms'])==set(REQUESTS),'marks')
    goal=c.goals(t['g'])
    truth=c.actual(t['g'],t['k'],goal)
    seen={}
    items={}
    for label,ns in REQUESTS.items():
        marks=report['arms'][label]
        check(set(map(int,marks))==set(ns),'deadline roster')
        readouts=[]
        for n in ns:
            z=methods[label][str(n)]
            row=marks[str(n)]
            pilot.validate(z)
            if z['sha'] not in seen:
                seen[z['sha']]=pilot.execute(z,t['x'],goal,stats)
            train,test=seen[z['sha']]
            misses=int(np.count_nonzero(train[:n]!=t['y'][:n])) if n else 0
            sign=int(misses>n*4)
            forecast=test^sign
            correct=forecast==truth
            hits=int(np.count_nonzero(correct))
            lower,_=c.floors(test,truth)
            c.eligible(row['execution'])
            readouts.append(row['fee'])
            paid=c.total(z['cost'],*readouts)
            eligible=t['ok'] and c.eligible(paid)
            expect=dict(artifact=z['sha'],prefix=z['prefix'],head=sign,fee=row['fee'],
                        execution=row['execution'],cumulative=paid,moves=26*n,
                        floor=lower,first=int(correct[:128].sum()),tail=int(correct[:,8:].sum()),
                        mask=np.packbits(correct).tobytes().hex(),prediction=c.sha(forecast.tobytes()),
                        feature=c.sha(test.tobytes()),q=hits/4096 if eligible else 0.,
                        hits=hits,ok=eligible)
            check(c.dump(row)==c.dump(expect),('grade',label,n))
            stat=z['detail']
            used=int(stat.get('cached',False))
            kept=stat.get('work',{}).get('retained',0)
            rank=stat.get('chosen',{}).get('index',0)
            items[label,n]=dict(hits=hits if eligible else 0,
                passed=int(eligible and hits*20>=19*4096),over=int(not eligible),
                cpu=paid['cpu'],wall=paid['wall'],rss=paid['kib'],saved=z['storage'],
                bytes=z['bytes'],cached=used,carry=int(kept>rank),
                trial=stat.get('work',{}).get('evals',0),
                head_cpu=row['fee']['cpu'],goal_cpu=row['execution']['cpu'],
                marginal_cpu=z['build']['cpu']+row['fee']['cpu'],
                artifact=z['sha'],output=expect['prediction'],state=z['post'])
            stats['grades']+=1
            stats['over']+=int(not eligible)
            stats['peak_cpu']=max(stats['peak_cpu'],paid['cpu'])
            stats['peak_kib']=max(stats['peak_kib'],paid['kib'])
            stats['max_state']=max(stats['max_state'],z['storage'])
    return items


def combine(units):
    def total(m,n,field):
        return sum(t[m,n][field] for t in units)
    segments={}
    for method,ns in REQUESTS.items():
        series={}
        for n in ns:
            group=[t[method,n] for t in units]
            fields=('hits','passed','over','cached','carry','trial','cpu','wall','marginal_cpu',
                    'goal_cpu','head_cpu')
            z={k:total(method,n,k) for k in fields}
            z.update(quality=z['hits']/(4096*len(units)),max_cpu=max(u['cpu'] for u in group),
                     max_kib=max(u['rss'] for u in group),max_answer=max(u['bytes'] for u in group),
                     max_saved=max(u['saved'] for u in group))
            series[n]=z
        segments[method]=dict(requests=series,
           all_served=sum(all(t[method,n]['passed'] for n in ns) for t in units))
    contrasts={}
    for method in ('erase','cache','fresh','memo','incremental'):
        edges=[]
        for n in STEPS:
            a,b=[segments[m]['requests'][n] for m in ('retain',method)]
            comparisons=[(t['retain',n],t[method,n]) for t in units]
            ratio=a['cpu']/b['cpu']
            edges.append(dict(delta=a['hits']-b['hits'],ratio=ratio,
                 more=sum(x['hits']>y['hits'] for x,y in comparisons),
                 fewer=sum(x['hits']<y['hits'] for x,y in comparisons),
                 different_output=sum(x['output']!=y['output'] for x,y in comparisons),
                 different_program=sum(x['artifact']!=y['artifact'] for x,y in comparisons),
                 different_state=sum(x['state']!=y['state'] for x,y in comparisons)))
        contrasts[method]=dict(steps=edges,twenty=edges[-1]['ratio']<=.8,
            within=all(v['delta']>-.01*len(units)*4096 for v in edges))
    return dict(cases=len(units),series=segments,retain_against=contrasts)


def run(lib):
    par=parameters()
    stats=Counter()
    details=defaultdict(list)
    all_cases=[]
    controls=[]
    dynamic=[]
    charges={}
    clocks=Counter()
    seq=[c.read(ROOT,stage) for stage in ('buy-uniform','service','grade-service','conditional-uniform')]
    for t,r,m,b in zip(*seq,strict=True):
        g,k=t['g'],t['k']
        try:
            pilot.tape(t)
            check(t['sha']==b['sha'] and charges.setdefault(g,r['load'])==r['load'],'load or bank')
            groups=calls(t,r,par[g],lib,stats)
            for n in (16,32):
                q=b['banks']['block-'+str(n)]
                if n in groups:
                    check(groups[n]==(q['offers'],q['errors'],q['work']),'paired offers')
                    stats['prior_banks']+=1
                cross=b['arms']['block-guided'+('-cold' if n==32 else '')]
                check(r['methods']['fresh'][str(n)]['sha']==cross['sha'],'same conditional release')
            row=checking(t,r['methods'],m,stats)
            all_cases.append(row)
            details[k].append(row)
            (dynamic if k in DYN else controls).append(row)
            if k in DYN:
                for n in STEPS:
                    z=r['methods']['fresh'][str(n)]
                    clocks[f'timing_{n}']+=int(z['spec'][0]==c.draw(g,k)[0][0])
                    clocks[f'memo_hit_{n}']+=row['memo',n]['cached']
                    clocks[f'carry_{n}']+=row['retain',n]['carry']
                    if n>4:
                        changed=int(z['spec'][0]!=r['methods']['fresh'][str(n//2)]['spec'][0])
                        clocks[f'changed_{n}']+=changed
            stats['tapes']+=1
            stats['tape_over']+=int(not t['ok'])
            stats['tape_cpu']+=t['cost']['cpu']
            stats['prior_cpu']+=r['load']['cpu']
        except Exception as exc:
            raise ValueError((g,k)) from exc
    # Compact breakdown by law. Full cost, state and quality are retained
    # for the aggregate and the separate structural and control cohorts.
    by_law={}
    for k,records in details.items():
        z=combine(records)['series']
        by_law[k]={name:dict(hits=[t['hits'] for t in series['requests'].values()],
                        cpu=series['requests'][REQUESTS[name][-1]]['cpu'],
                        all_served=series['all_served']) for name,series in z.items()}
    return dict(stats=stats,timing=clocks,all=combine(all_cases),
                changed=combine(dynamic),controls=combine(controls),law=by_law)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--lib',type=Path,default=CACHE/'service_audit.so')
    print(c.dump(run(parser.parse_args().lib)).decode())
