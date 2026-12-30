"""Public operational check. Run as reconcile.review.service_audit with RECONCILE_ASSIGN_LIB set."""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
import base64
import json
import lzma
import math
import numpy as np
from lab.exchange import compile_edit
from reconcile.archive import read,HERE
from reconcile.baselines import Problem
from reconcile.assign import fit
from work.route import canonical
if __package__:
    from .coupling_training import pool,draw,device,sha,digest
    from .coupling_deploy import direct
    from .coupling_math import require
    from .value_check import proposals,forecasts,exhaustive
else:
    from coupling_training import pool,draw,device,sha,digest
    from coupling_deploy import direct
    from coupling_math import require
    from value_check import proposals,forecasts,exhaustive


ARMS = ['memo','permanent','fresh','em','positive','incremental']
LAWS = ['installed','direct','range','peak']


def body(spec,edits):
    return spec,edits,compile_edit(spec,edits).dump()


def forecast(program,rows,flip):
    return (direct(program[0],program[1],rows)[0]^flip).tolist()


def locks(group,kind,source,history):
    """Rebuild only missing early pivots. Reuse 16/32 locks and observed EM trace lengths."""
    tape = source[f'base/{group}-{kind}-active.json'][0]
    values = source[f'values/{group}-{kind}.json'][0]
    world,flip = device(group,kind)
    public,labels = pool(world,flip,group)
    paid = tape['paid']
    require(public==tape['pool'] and len(set(i for i,_ in paid))==len(paid)==32 and
            all(v==labels[i] for i,v in paid),'public evidence')
    task = Problem(public)
    law = max(task.base,key=task.base.get)
    out = {}
    for cap in (4,8,16,32):
        prefix = paid[:cap]
        calls = 3
        if cap < 16:
            choice = LAWS[int(task.laws(prefix)[0].argmax())]
            spec = ['direct',list(range(9)),[]]
            if choice!='installed':
                spec,_,log = task.mixture(prefix,choice)
                calls += sum(map(len,log))
            offers,_ = proposals(spec,public,prefix)
            edits,_ = exhaustive(offers,forecasts(history,offers,'live'))
        else:
            lock = tape['locks'][str(cap)]
            spec = lock['graphs']['em']['spec']
            inference = lock['inference']
            choice = inference['best']
            if choice!='installed':
                calls += sum(map(len,inference['stats'][choice]['trials']))
            record = values[str(cap)]
            require(record['pivot']==spec and record['paid']==lock['prefix']==sha(prefix),'saved lock')
            edits = record['arms']['live']['choices']
        fresh,em = body(spec,edits),body(spec,[])
        if cap >= 16:
            for name,graph in [('live',fresh),('zero',em)]:
                require(digest(graph[2].encode())==record['arms'][name]['raw'],'endpoints')
        # Sum from scratch in purchase order, matching the serialized add-only state.
        pos = [i for i,v in prefix[2:] if v!=flip]
        total = np.zeros(task.f[law].shape[1:])
        for i in pos:
            total += task.f[law][i]
        p,q,*_ = fit(total)
        size = len(canonical(dict(added=len(pos),total=total.tolist())))
        queries,target = draw(world,flip,4250710+64*group+cap,64)
        out[cap] = (calls,fresh,em,body([law,p,q],[]),size,queries,target)
    return out,public,paid,flip


def main():
    path = HERE/'service.xz.b64'
    data = json.loads(lzma.decompress(base64.decodebytes(path.read_bytes())))
    published = json.loads((HERE/'service.json').read_bytes())
    require(len(data)==64 and digest(path.read_bytes())==published['sha256'],'archive')
    source = read()
    blocks = [source[f'forced/{j}.json'][0] for j in range(500)]
    require(list(map(sha,blocks))==source['values/key']['blocks'],'training commitments')
    history = [offer for block in blocks for row in block for offer in row['selected']]
    costs,maximum,counts = {},Counter(),Counter()
    per_stream = {}
    for kind,g in product(('range','peak'),range(16)):
        info,public,paid,code = locks(g,kind,source,history)
        for caps in ((32,),(4,8,16,32)):
            n = len(caps)
            unit = data[f'{g}-{kind}-{n}']
            order = ARMS.copy()
            Random(481210+64*g+n+int(kind=='peak')).shuffle(order)
            require(unit['order']==order and set(order)==set(unit['arms']) and
                    unit['targets']=={str(i):info[i][-1] for i in caps},'service schedule')
            for arm in order:
                history_rows = unit['arms'][arm]
                require(set(history_rows)==set(map(str,caps)),'deadlines')
                line = costs.setdefault(f'{n}/{kind}/{arm}',dict(cpu=0.,wall=0.,calls=0,reuse=0,
                                         saved=0,peak=0,missed=0,hits=[0]*n))
                total,previous,cache,failed = 0.,0,None,False
                for j,cap in enumerate(caps):
                    row = history_rows[str(cap)]
                    program_calls,fresh,em,positive,state_size,x,y = info[cap]
                    if failed:
                        require(row=={'missed':True,'hits':0},'late request after failure')
                        line['missed']+=1
                        continue
                    keep = False
                    size = 0
                    if arm in ('memo','permanent'):
                        if cache:
                            new = paid[previous:cap]
                            keep = (arm=='permanent' or
                                    forecast(cache,[public[i] for i,v in new],code)==[v for i,v in new])
                            counts[arm+'_checks'] += 1
                            if arm=='memo':
                                counts['memo_gate_records'] += len(new)
                        if not keep:
                            cache = fresh
                        previous = cap
                        chosen = cache
                        size = len(canonical(dict(raw=cache[2],n=cap)))
                    elif arm in ('positive','incremental'):
                        chosen,program_calls = positive,1
                        if arm=='incremental':
                            size = state_size
                    else:
                        chosen = em if arm=='em' else fresh
                    expected = dict(prefix=sha(paid[:cap]),raw=digest(chosen[2].encode()),
                                    size=len(chosen[2].encode()),saved=size,reuse=keep,
                                    guesses=forecast(chosen,x,code),calls=0 if keep else program_calls)
                    require(all(row[k]==v for k,v in expected.items()),(g,kind,arm,cap,'action'))
                    require(all(math.isfinite(row[k]) and row[k]>0 for k in ('cpu','wall','peak')),
                            'invalid time or memory')
                    total += row['cpu']
                    failed = total>5 or size>4194304 or row['peak']>1048576
                    hits = 0 if failed else sum(a==b for a,b in zip(row['guesses'],y,strict=True))
                    require(failed==row['missed'] and hits==row['hits'],'charge or grade')
                    for field in ('cpu','wall','calls','reuse'):
                        line[field] += row[field]
                    for field in ('saved','peak'):
                        line[field] = max(line[field],row[field])
                    line['hits'][j] += hits
                    line['missed'] += int(failed)
                    counts['predictions'] += len(x)
                    counts['deadlines'] += 1
                    counts['graph_bytes_used'] += row['size']
                    counts['new_graph_bytes'] += row['size']*int(not keep)
                    counts['solver_calls'] += row['calls']
                    counts['misses'] += int(failed)
                    maximum['cpu_seconds_stream'] = max(maximum['cpu_seconds_stream'],total)
                    maximum['peak_kib'] = max(maximum['peak_kib'],row['peak'])
                    maximum['mutable_bytes'] = max(maximum['mutable_bytes'],size)
                per_stream[g,kind,n,arm] = total
    require(costs==published['totals'],'published totals')
    contrasts = {}
    for kind,n,ref in product(('range','peak'),(4,1),('fresh','em')):
        a,b = [costs[f'{n}/{kind}/{key}'] for key in ('memo',ref)]
        contrasts[f'{n}/{kind}/memo-{ref}'] = dict(
            cpu_saving_percent=round(100*(1-a['cpu']/b['cpu']),6),
            reached_ten_percent=sum(per_stream[g,kind,n,'memo']<=.9*per_stream[g,kind,n,ref]
                                    for g in range(16)),
            hit_delta=[x-y for x,y in zip(a['hits'],b['hits'],strict=True)])
    return dict(archive=digest(path.read_bytes()),totals_sha=sha(costs),counts=dict(counts),
                max_usage=dict(maximum),memo_comparisons=contrasts,
                omitted_from_service=['pool acquisition','offline training','immutable setup','grading'])


if __name__=='__main__':
    print(json.dumps(main(),sort_keys=True,indent=2))
