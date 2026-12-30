"""Pilot reconstruction with fresh histories and an independent batched D01 interpreter."""
import base64
from collections import Counter
from hashlib import sha256
import json
import lzma
from pathlib import Path

import numpy as np
from bookflow.compile import build  # shared emitter for deployment bytes only
if __package__:
    from . import inverse_check as a
else:
    import inverse_check as a

check = a.check
METRICS = ('terminal','histories','rows')
KINDS = ['status','balance','keep','invert','wire']


def group(h):
    data = Path('bookflow',f'pilot-{h}.xz.b64').read_bytes()
    raw = lzma.decompress(base64.b64decode(data.strip(),validate=True))
    rows = list(map(json.loads,raw.splitlines()))
    check([(x['group'],x['kind'],x['side']) for x in rows]==[
        (h,s[0],j) for j,s in a.allocations(h)],'allocation')
    return rows


def interpret(obj,tapes):
    # One SIMD lane per reset tape. Reads see the row of cells at the start of the token.
    x = np.asarray(tapes,dtype=np.int64).reshape(len(tapes),-1)
    cells = [np.full(len(x),v,np.int64) for v in obj['initial']]
    actions = []
    for op,*args in obj['nodes']:
        if op=='gather':
            args[1] = np.asarray(args[1],dtype=np.int64)
        actions.append((op,args))
    got = np.empty_like(x)
    for tick,symbol in enumerate(x.T):
        later = cells[:]
        regs = []
        for op,params in actions:
            if op=='input':
                v = symbol
            elif op=='constant':
                v = params[0]
            elif op=='read':
                v = cells[params[0]]
            elif op=='write':
                later[params[0]] = regs[params[1]]
                v = None
            elif op=='compare':
                i,j = params
                v = regs[i]==regs[j]
            elif op=='select':
                i,j,k = params
                v = np.where(regs[i],regs[j],regs[k])
            elif op=='affine':
                i,j,k = params
                v = regs[i]*j+k
            elif op=='combine':
                i,j = params
                v = regs[i]+regs[j]
            elif op=='gather':
                i,table = params
                check(np.min(regs[i])>=0,'negative gather')
                v = table[regs[i]]
            else:
                raise ValueError('unexpected instruction')
            regs.append(v)
        got[:,tick] = regs[obj['out']]
        cells = later
    frames = got.reshape(len(x),-1,16)
    check(not np.any(frames[:,:,:15]) and np.isin(frames[:,:,15],(0,1)).all(),'outputs')
    return frames[:,:,15]


def projection(paid):
    costs = []
    for i in range(8):
        wrong = sum(x[8+i]!=y for ts,ys in paid for x,y in zip(ts,ys,strict=True))
        costs.append(min(wrong,len(paid)*12-wrong))
    best = costs.index(min(costs))
    return ['wire',best] if best else ['keep']


def fit(pred,truth):
    votes = [[int(((pred==i)&(truth==j)).sum()) for j in range(2)] for i in range(2)]
    return [int(u<v) for u,v in votes],votes


def grade(spec,paid,goals,target,cache,meter):
    tag = tuple(spec)
    if tag not in cache:
        raw = build(tag).dump().encode()
        obj = json.loads(raw)
        digest = sha256(raw).hexdigest()
        check(a.sha(obj)==digest,'serialization')
        meta = dict(spec=spec,hash=digest,bytes=len(raw),cells=len(obj['initial']),nodes=len(obj['nodes']))
        held = interpret(obj,goals)
        check(np.array_equal(held,[a.scan(tag,t) for t in goals]),'D01 held outputs')
        cache[tag] = meta,obj,held,{}
        meter.update(programs=1,test_tokens=len(goals)*24*16)
    meta,obj,held,observed = cache[tag]
    missing = [(a.sha(t),t) for t,y in paid if a.sha(t) not in observed]
    if missing:
        inputs = [t for key,t in missing]
        predictions = interpret(obj,inputs)
        check(np.array_equal(predictions,[a.scan(tag,t) for t in inputs]),'D01 fit outputs')
        observed.update((key,pred) for (key,t),pred in zip(missing,predictions,strict=True))
    bits = np.stack([observed[a.sha(t)] for t,y in paid])
    labels = np.array([y for t,y in paid])
    head,votes = fit(bits,labels)
    meter.update(fits=1,fit_tokens=bits.size*16)
    projected = np.take(head,held)
    ok = projected==target
    return dict(meta,head=head,votes=votes,digest=a.sha(projected.tolist()),
                terminal=int(ok[:,-1].sum()),histories=int(ok.all(1).sum()),rows=int(ok.sum()))


def decisions(log,inputs,design,buyer,truth):
    rows = log['paid']
    banks = a.inverse(log,inputs,design,buyer)
    check(all(a.scan(truth,t)==y for t,y in rows),'response')
    selected = {'start':['keep']}
    snapshots = {}
    eligible = ('keep',) if truth==('invert',) else truth
    for n,suffix in ((16,''),(32,'32')):
        key = str(n)
        check(eligible in banks[key] and log['cold'+key]['covers'] is True,'coverage')
        check(a.trim(log['library'+key])==dict(rows=n*12*8),'library')
        detail = log['selection'][key]
        selected['library'+suffix] = projection(rows[:n])
        selected['medoid'+suffix] = detail['best']
        selected['first'+suffix] = detail['first']
        selected['reference'] = list(truth)
        snapshots[key] = selected.copy()
    return snapshots


def conflict(row,truth,inputs,design):
    path = row['paths']['passive']
    paid = path['paid']
    candidates,flip,_ = a.initialize(paid)
    for t,y in paid[8:16]:
        candidates = a.keep(candidates,a.forecast(candidates,[t],flip)[:,0],y)
    for q in candidates:
        check(all([b^flip for b in a.scan(q,t)]==y for t,y in paid[:16]),'compatible rival')
    log = path['selection']['16']
    selected = candidates[log['selected']]
    check(selected!=truth and truth in candidates,'missed alternative')
    def different(t):
        return a.scan(selected,t)!=a.scan(truth,t)
    late = next(j for j,t in enumerate(inputs['late']) if different(t))
    turn,offer = next((j,k) for j,menu in enumerate(inputs['offered'])
                      for k,t in enumerate(menu) if different(t))
    t = inputs['offered'][turn][offer]
    design_bits = [[a.scan(q,t)[-1] for t in design] for q in candidates]
    votes = [sum(u==v for other in design_bits for u,v in zip(bits,other))
             for bits in design_bits]
    check(votes.index(max(votes))==log['selected'],'public vote')
    return dict(group=row['group'],kind=truth[0],side=row['side'],paid=a.sha(paid[:16]),
                support=candidates,design_hits=votes,truth=candidates.index(truth),
                first_late=late,unused=[turn,offer],choice=a.scan(selected,t),host=a.scan(truth,t),
                held=[path['results']['16']['medoid'][name] for name in METRICS])


def inspect(row,truth,inputs,design,goals):
    check(row['spec']==list(truth) and row['source']==a.sha(inputs),'world or public tapes')
    check(set(row['paths'])==set(a.BUYERS),'buyer allocation')
    graphs = {b:decisions(row['paths'][b],inputs,design,b,truth) for b in a.BUYERS}
    check(len({a.sha(t) for t in design+goals})==160,'held overlap')
    target = [a.scan(truth,t) for t in goals]
    check(a.sha(list(zip(goals,target)))==row['goals'],'held targets')
    cache,meter = {},Counter()
    for buyer in a.BUYERS:
        log = row['paths'][buyer]
        check(set(log['results'])=={'16','32'},'budgets')
        for key,items in graphs[buyer].items():
            paid = log['paid'][:int(key)]
            scores = {name:grade(s,paid,goals,target,cache,meter) for name,s in items.items()}
            check(a.sha(scores)==a.sha(log['results'][key]),'deployment grades')
            check(scores['reference']['histories']==128,'reference')
    check(len({meta['hash'] for meta,*_ in cache.values()})==len(cache),'cache key')
    check(dict(meter)==a.trim(row['judge'],'grade_cpu'),'judge bill')


def totals(rows):
    tables,steps,summary = {},{},{}
    for b in a.BUYERS:
        costs = [r['paths'][b] for r in rows]
        total,peak = Counter(),Counter()
        for log in costs:
            total.update(commands=32*12*16,replies=32*12,resets=32)
            for key in ('16','32'):
                for label,record in [('incremental',log['selection'][key]),('fresh',log['cold'+key])]:
                    field = label+key+'_rows'
                    v = record['work']['rows']
                    total[field] += v
                    peak[field] = max(peak[field],v)
        steps[b] = dict(total=total,peak=peak)
        for kind in KINDS:
            subset = [r['paths'][b] for r in rows if r['kind']==kind]
            path = np.array([d['counts']+[d['cold32']['count']] for d in subset])
            check((np.diff(path,axis=1)<=0).all(),'monotonicity')
            summary[b+'/'+kind] = dict(unique=(path==1).sum(0).tolist(),
                off_first=sum(e['index']!=0 for d in subset for e in d['events']),
                min_initial=int(path[:,0].min()),max_initial=int(path[:,0].max()))
            for cap in ('16','32'):
                outcomes = [d['results'][cap] for d in subset]
                tables[b+'/'+kind+'/'+cap] = {arm:[sum(t[arm][metric] for t in outcomes)
                    for metric in METRICS] for arm in outcomes[0]}
    judge = Counter()
    maximum = Counter()
    for row in rows:
        judge.update(a.trim(row['judge'],'grade_cpu'))
        for path in row['paths'].values():
            for outcomes in path['results'].values():
                for grade_row in outcomes.values():
                    for field in ('bytes','cells','nodes'):
                        maximum[field] = max(maximum[field],grade_row[field])
    return dict(source=a.sha(rows),tables=tables,bills=steps,cohorts=summary,judge=judge,largest=maximum)


def audit(groups=range(8)):
    all_rows,ambiguous = [],[]
    for h in groups:
        cohort = group(h)
        inputs = a.public(h)
        design = a.tapes(h,'quadrature',32,24)
        goals = a.tapes(h,'goals',128,24)
        for j,((side,rule),row) in enumerate(zip(a.allocations(h),cohort,strict=True)):
            try:
                inspect(row,rule,inputs,design,goals)
                if row['paths']['passive']['results']['16']['medoid']['terminal']<128:
                    ambiguous.append(conflict(row,rule,inputs,design))
            except Exception as exc:
                raise ValueError((h,rule[0],side)) from exc
            if side:
                for buyer in a.BUYERS:
                    first = cohort[j-1]['paths'][buyer]
                    second = row['paths'][buyer]
                    check(first['paid'][:8]==second['paid'][:8] and
                          first['events'][0]==second['events'][0],'commission twins')
        all_rows.extend(cohort)
    return dict(totals(all_rows),ambiguous=ambiguous)


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True))
