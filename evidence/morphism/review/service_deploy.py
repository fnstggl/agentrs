"""Read service requests, check billing and rescore transmitted answers."""
from collections import Counter
from itertools import product
from random import Random
import json
import re

if __package__:
    from . import probe_deploy as p
else:
    import probe_deploy as p

check,r = p.check,p.r
METHODS = ['carry','memo','erase','cold','greedy','witness','public']
CAPS = [8,12,16,32]
UPDATES = [8,10,12,13,14,15,16,32]


def size(v):
    return len(json.dumps(v,separators=(',',':'),allow_nan=False).encode())


def stream(panel,paid,target):
    ids = Random((panel['tape']+18000005)*100+9).sample(range(4**9),64)
    words = [[a//4**j%4 for j in range(9)] for a in ids]
    requests = {}
    for t,n in enumerate(CAPS):
        queries = words[16*t:16*t+16]
        truth = [r.observe(target['graph'],target['labels'],w)[-1] for w in queries]
        requests[n] = (paid[:n],queries,truth)
    return requests


def delivery(item,request,known,bound,states):
    rows,queries,truth = request
    check(item['paid']==r.sha([rows,queries]),'request digest')
    y = item['answers']
    check(len(y)==16 and all(type(a) is int and 0<=a<4 for a in y),'answer format')
    check(type(item['vm']) is str and re.fullmatch('[0-9a-f]{64}',item['vm']),'program digest')
    if bound is not None:
        check(item['vm']==bound,'expected VM')
    raw_size = item['bytes']-size([rows,queries])-size(y)
    check(raw_size in (131+10*states,141+10*states),'serialization')
    program = known.get(item['vm'])
    if program is not None:
        g,head,length = program
        check(length==raw_size and y==[r.observe(g,head,w)[-1] for w in queries],'execution')
    miss = item['cpu']>2_000_000_000 or item['stored']>1_000_000 or item['steps']>10_000_000
    check(item['miss'] is miss,'cap')
    right = sum(a==b for a,b in zip(y,truth,strict=True))
    check(item['correct']==(0 if miss else right),'accuracy')
    return Counter(attested=int(program is not None),bound=int(bound is not None),requests=1,
                   answers=16,nominal=right,correct=item['correct'],miss=int(miss),bytes=item['bytes'])


def witness(info,stored,states,compatible,cost):
    if compatible:
        check(info==dict(unchanged=1,solutions=1,attempted=1,steps=cost) and stored==2,
              'shortcut witness')
    else:
        check(0<info['expanded']<=15000 and info['capped']==int(info['expanded']==15000)
              and info['expanded']+info.get('duplicate',0)+info['unvisited']==info['attempted']
              and 0<=info['solutions']<=32 and info['steps']>0,'witness budget')
        # With one-digit states a copied row adds eight bytes and the
        # clone index saves one compared with the sentinel -1.
        n = info['solutions']
        options = [1+(8*states+7)*n+7*i for i in range(n+1)] if n else [2]
        check(stored in options and bool(info.get('fallback'))==(n==0),'witness storage')
    return info['steps']


def counts(base):
    graph,lamps = base['graph'],base['labels']
    n = len(graph)
    exits = [sum(l!=lamps[x] for x in row for l in lamps) for row in graph]
    return sum(4*(n-1)*(1+exits[v]) for i,row in enumerate(graph)
               for x in row for v in range(n) if v not in (i,x))


def bank(info,stored,base,compatible,prior,cost,rest,bill,delta):
    if compatible:
        check(info=={'shortcut':True} and not stored and delta==cost and not prior,'shortcut public')
        return 0,False
    rank = info['ranking']
    s = rank['survivors']
    count = rank['consistent']
    graph_size = len(base['graph'])
    check(0<s<=count<=info['total']==rank['scripts'] and stored==(4*graph_size+5)*count
          and rank['ranking_steps']==s*(cost+2304) and not rank['base']
          and 0<=rank['index']==rank['best']<s,'public bank')
    screen = delta-cost-rank['ranking_steps']
    if prior:
        check(info['total']==prior and 'filter' not in info,'bank reuse')
        minimum = count
    else:
        q = info['filter']
        check(info['total']==counts(base) and q['retained']==count and
              count<=q['scripts']<=info['total'],'initial bank')
        screen -= q.get('pair_edges',0)+q.get('refinement_edges',0)
        minimum = q['scripts']
        rest = cost
    check(info['total']+(rest-1)*minimum<=screen<=rest*info['total'],'screen advances')
    if bill is not None:
        check(rank==dict(bill['filtered'],scripts=info['total']),'filtered rank')
        if not prior:
            check(info['filter']==bill['filter'] and screen==bill['steps'],'fresh screen')
    return count,not (bill is not None and not prior)


def editor(detail,method,name,old,n,history,bills,costs,compatible):
    warm = name=='multi' and method in ('carry','memo')
    times = [j for j in UPDATES if old<j<=n] if name=='multi' and method in METHODS[:3] else [n]
    table = detail if method=='greedy' else detail[:-1]
    check([z[0] for z in table]==times,'edit schedule')
    extra = total = 0
    for j,tested,rejected,steps,best in table:
        ref = history[j] if warm or (j==8 and method!='greedy') else None
        if j>=16 and not warm:
            ref = bills[('greedy' if method=='greedy' else 'cold')+('32' if j==32 else '')]
        if ref:
            check([tested,rejected,steps,best]==[ref[k] for k in ('tested','rejected','steps','best')],
                  'edit log')
        if compatible[j]:
            check(tested==rejected==best==0 and steps==costs[j],'edit shortcut')
        else:
            previous = history[UPDATES[UPDATES.index(j)-1]] if warm and j>8 else None
            parents = 1+(len(previous['memory']) if previous else 0)
            padded = j*(5 if j==8 else 7 if j==32 else 6)
            check(0<=rejected<=tested and best>=0 and steps==costs[j]+(parents+tested)*padded,
                  'edit advances')
        total += steps
    if method in ('carry','memo'):
        extra = size(ref['memory'])
    if method!='greedy':
        tested,unique,steps = detail[-1]
        check(0<unique<=tested and steps>=(tested+1)*n*(5 if n==8 else 7 if n==32 else 6)+
              (2*unique+1)*864,'vote work')
        if warm and n>=16:
            q = bills['live' if n==16 else 'reopen']['choice']
            check(detail[-1]==[q['expansion']['tested'],q['choice']['unique'],q['steps']],
                  'vote receipt')
        total += steps
    return total,extra


def tables(panel,active,history,requests,target):
    candidates = {}
    for graph in list(panel['graphs'].values())+list(active['graphs'].values())+[
            row['graph'] for row in panel['path']]:
        candidates[r.sha(graph)] = graph
    by_vm = {}
    for n,(rows,queries,truth) in requests.items():
        by_vm[n] = {}
        for graph in candidates.values():
            desc = p.deploy(graph,rows,target)
            by_vm[n][desc['vm']] = graph,desc['labels'],desc['size']
    return by_vm


def fixed(active,stream,method,n):
    if n<16:
        return None
    suffix = '32' if n==32 else ''
    key = {'public':'filtered'+suffix,'greedy':'greedy'+suffix}.get(method)
    if stream=='multi' and method in ('carry','memo'):
        key = 'live' if n==16 else 'reopen'
    if stream=='final' and method=='witness':
        key = 'witness32'
    return active['results'][str(n)][key]['vm'] if key else None


def verify(panel,a,q,summary,maxima):
    h,i,k = [panel[s] for s in ('group','case','kind')]
    check((h,i,k)==(q['group'],q['case'],q['kind']) and q['peak']>0,'assignment')
    base,target = p.tapes(panel)
    paid = p.evidence(panel,a,base,target)
    requests = stream(panel,paid,target)
    bills = a['bills']
    history = dict(zip(UPDATES,panel['path'][:3]+[e['updated'] for e in a['purchase']['events']]
                       +[bills['reopen']['search']],strict=True))
    known = tables(panel,a,history,requests,target)
    costs = {n:sum(len(w) for w,v in paid[:n]) for n in UPDATES}
    fits = {n:p.buyer.compatible(base,paid[:n]) for n in UPDATES}
    seen = {}
    check(set(q['runs'])=={'multi','final'},'streams')
    for name,run in q['runs'].items():
        expected = METHODS.copy()
        Random(str((h,i,name))+'/order').shuffle(expected)
        check(run['order']==expected and set(run['result'])==set(expected),'order')
        chosen = {}
        multi = name=='multi'
        for method,log in run['result'].items():
            check(log['load']>=0 and log['model']==(25220 if method in METHODS[:4] else 0),
                  'model')
            outputs = log['outputs']
            check([z['n'] for z in outputs]==(CAPS if multi else [32]),'request caps')
            prior = old = steps = wall = 0
            cpu = log['load']
            for z in outputs:
                n,work = z['n'],z['work']
                check(z['cpu']>=cpu and z['wall']>=wall,'chronology')
                cpu,wall = z['cpu'],z['wall']
                rows,queries,truth = requests[n]
                bound = fixed(a,name,method,n)
                states = len(base['graph'])
                if fits[n]:
                    bound = p.deploy(base['graph'],rows,target)['vm']
                counts = delivery(z,requests[n],known[n],bound,states)
                signature = (z['answers'],z['bytes'])
                check(seen.setdefault((n,z['vm']),signature)==signature,'repeated execution')
                delta = z['steps']-steps-costs[n]-160
                extra = z['stored']-size(rows)
                if method=='public':
                    bill = bills.get('enumerate'+('32' if n==32 else '')) if n>=16 else None
                    [info] = work
                    prior,bounded = bank(info,extra,base,fits[n],prior,costs[n],costs[n]-costs.get(old,0),
                                         bill,delta)
                    counts['screen_bounded'] += int(bounded)
                elif method=='witness':
                    [info] = work
                    check(delta==witness(info,extra,states,fits[n],costs[n]),'witness steps')
                    if not multi:
                        check(dict(info,cpu=bills['witness32']['cpu'])==bills['witness32'],
                              'witness replay')
                else:
                    advances,memory = editor(work,method,name,old,n,history,bills,costs,fits)
                    check(extra==memory+(size(rows) if method=='memo' else 0),'retained memory')
                    check(delta==advances,'editor steps')
                counts.update(advances=delta+costs[n]+160,stored=z['stored'])
                key = f'{name}_{method}_{n}'
                summary.setdefault(key,Counter()).update(counts)
                maxima |= Counter(steps=z['steps'],stored=z['stored'],model=log['model'])
                old,steps = n,z['steps']
                chosen[method,n] = z
        for n in (CAPS if multi else [32]):
            def equal(left,right,fields):
                check(all(chosen[left,n][s]==chosen[right,n][s] for s in fields),'parity')
            common = ['answers','vm','bytes']
            equal('carry','memo',common+['steps','work'])
            equal('erase','cold',common)
            check(chosen['erase',n]['work'][-2:]==chosen['cold',n]['work'],'cold edits')
            if not multi or n==8:
                equal('carry','cold',common+['steps','work'])


def group(h):
    files,rows = {},[]
    for stem in (f'panel-{h}',f'probe-{h}-active',f'service-{h}'):
        data,files[stem] = p.archive(stem)
        check([(v['group'],v['case'],v['kind']) for v in data]==
              list(product([h],range(16),r.KINDS)),'cohort')
        rows.append(data)
    summary,maxima = {},Counter()
    for panel,a,q in zip(*rows,strict=True):
        try:
            verify(panel,a,q,summary,maxima)
        except ValueError as exc:
            raise ValueError((h,q['case'],q['kind'],str(exc))) from exc
    return dict(files=files,summary=summary,maxima=maxima)


def aggregate(groups):
    files,summary,maxima,correct = {},{},Counter(),{}
    for result in groups:
        files.update(result['files'])
        maxima |= Counter(result['maxima'])
        for key,stats in result['summary'].items():
            summary.setdefault(key,Counter()).update(stats)
            correct.setdefault(key,[]).append(stats['correct'])
    return dict(files=files,summary=summary,maxima=maxima,correct=correct)


if __name__=='__main__':
    print(json.dumps(aggregate([group(h) for h in range(8)]),sort_keys=True))
