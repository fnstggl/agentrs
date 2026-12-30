"""Paired history analysis. Recompute per-word outcomes from the public trial."""
from pathlib import Path
from collections import defaultdict
from itertools import product
from statistics import mean
import sys,json
import numpy as np
from .tread_trial import digest
from .worlds.tread import device,read
from .graph import check


def pairs(folder):
    for h in range(84101,84109):
        path=Path(folder)/f'h{h}.jsonl'
        lines=path.read_text().splitlines()
        grades=path.with_suffix('.grade').read_text().splitlines()
        check(len(lines)==33 and len(grades)==32)
        bill=json.loads(lines[0])
        for j,(line,raw) in enumerate(zip(lines[1:],grades,strict=True)):
            job=json.loads(line)
            g=json.loads(raw)
            check(g['job_digest']==digest(job))
            k=job['payload']
            check((k['history'],k['job'],k['kind'],job['buy'])==
                  (h,j//8,['keep','relabel','two','three'][(j//2)%4],j%2==0))
            if j%2==0:
                first=(job,g)
            else:
                check(job['meta']['root']==first[0]['meta']['root'])
                yield bill,first,(job,g)


def values(job,g):
    payload=job['payload']
    h,j,kind=[payload[name] for name in ('history','job','kind')]
    target=device(h,j,kind)
    truth=np.array([read(target,w) for w in payload['exam']])
    def coord(w):
        return tuple(w.count(i)%4 for i in range(4))
    def number(w):
        a,b,c,d=coord(w)
        return ((a*4+b)*4+c)*4+d
    check([coord(w) for w in payload['exam']]==list(product(range(4),repeat=4)))
    rows=payload['rows']
    check(all(read(target,w)==y for w,y in rows))
    keys=[number(w) for w,_ in rows]
    check(len(set(keys))==32)
    check([m['a'] for m in job['trace']]==keys[8:16])
    s=g['scores']
    check(digest(payload['graphs']['learned'])==job['meta']['frozen'])
    for k in (16,32):
        def get(arm):
            score=s[arm][str(k)]
            hits=np.array(list(map(int,score['pred'])))==truth
            check(int(hits.sum())==score['hits'])
            return hits
        full=get('learned')
        check(s['restored'][str(k)]==s['learned'][str(k)])
        check(s['batch'+str(k)][str(k)]==s['replay'+str(k)][str(k)])
        if k==16:
            check(s['learned']['16']==s['batch16']['16'])
        val={arm:get(arm).mean() for arm in s if str(k) in s[arm]}
        for name in ['batch','library','point','replay']:
            val[name]=val.pop(name+str(k))
        val['parent']=max(val['parent0'],val['parent1'])
        val['strong']=max(val['library'],val['solo'],val['batch'],val['point'])
        for a in ('learned','solo','batch'+str(k),'repeat'):
            name='batch' if a.startswith('batch') else a
            val['novel_'+name]=np.delete(get(a),keys[:k]).mean()
            val['floor_'+name]=s[a][str(k)]['floor']/256
            val['exact_'+name]=int(s[a][str(k)]['exact'])
        r=s['learned'][str(k)]
        val['unfit']=1-val['learned']-val['floor_learned']
        val['occupied']=r['occupied']
        val['joins']=int(r['states']>16)
        val['moves']=sum(len(w) for w,_ in rows[:k])
        val['eligible']=int(job['meta']['16']['joins']>0)
        val['choices']=job['meta']['16']['candidates']
        yield val


def report(folder):
    groups=defaultdict(list)
    totals=defaultdict(float)
    for bill,(row,g),(blind,z) in pairs(folder):
        p=row['payload']
        if p['kind']=='keep' and p['job']==0:
            for key in ('moves','resets','cpu_ns','grammar_proposals','kept_array_bytes'):
                totals['practice_'+key]+=bill[key]
        for key,n in row['meta']['timing'].items():
            totals[key+'_ns']+=n
        totals['grade_pair_wall_ns']+=g['elapsed_ns']+z['elapsed_ns']
        for k,v,b in zip([16,32],values(row,g),values(blind,z),strict=True):
            v['blind']=b['learned']
            v['blind_moves']=b['moves']
            for name in ('blind','repeat','batch','cut','library','solo','expected',
                         'parent','strong','anchor','point','modal'):
                v['delta_'+name]=v['learned']-v[name]
            v['saved_floor']=v['floor_solo']-v['floor_learned']
            groups[p['kind']+str(k)].append(v)
    idx=np.random.default_rng(747).integers(0,8,size=(20000,8))
    def aggregate(rows):
        check(len(rows)==32)
        def summarize(key):
            v=np.array([r[key] for r in rows]).reshape(8,4).mean(1)
            avg=float(v.mean())
            if key.startswith('delta_') or key in ('saved_floor','learned','batch','solo','blind'):
                lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
                return [avg,float(lo),float(hi)]
            return avg
        return {key:summarize(key) for key in sorted(rows[0])}
    return dict(groups={name:aggregate(r) for name,r in groups.items()},total=totals)


if __name__=='__main__':
    print(json.dumps(report(sys.argv[1]),indent=2,sort_keys=True))
