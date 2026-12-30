"""Frozen donors on the planned refill shift with a same-mode structural alternative."""
import json
from random import Random
from itertools import combinations
from time import process_time
import resource
import sys

from lab.graph import check
from work.route import canonical,commit_once
from .reuse import binding,anonymize
from .host import related,world,trial,outcomes
from .study import deploy,code
from .practice import GROUPS,TMP,ROOT


def new_goals(h):
    r=Random(925103+h)
    def equip(p):
        return sum((r.random()<p)<<j for j in range(8))
    def word():
        w=[equip(.72),256+r.randrange(5)]
        for _ in range(3):
            w.extend([261+equip(.55),256+r.randrange(5)])
        return w
    words=[word() for _ in range(128)]
    check(len(set(map(tuple,words)))==128)
    return words


def wrong(fragment):
    if fragment is None:
        return None
    columns,mode=fragment
    base=[sum(((col>>i)&1)<<j for j,col in enumerate(columns)) for i in range(5)]
    for swap in (True,False):
        for j,k in combinations(range(8),2):
            mask=(1<<j)|(1<<k)
            for a,u in enumerate(base):
                if (u&mask).bit_count()!=1:
                    continue
                for b,v in enumerate(base):
                    if swap and (u^v)&mask!=mask:
                        continue
                    rows=base.copy()
                    rows[a]^=mask
                    if swap:
                        rows[b]^=mask
                    alt=anonymize(rows+[mode])
                    if alt!=fragment:
                        return alt
    raise ValueError('no admissible alternative')


def compare(r,records):
    h,k=r['group'],r['kind']
    law=related(h,k) if k in ('return','spend') else world(h,k,True)
    old,new=records
    data=old['data']
    check(data==new['data'] and all(outcomes(law,trial(*a))==y for a,y in data))
    raw={}
    actual=anonymize([sum(1<<z for z in t) for t in law[0]]+[int(law[1])])
    raw['privileged']=code(binding(actual,data)[0])
    evidence={}
    for name,record in [('first',old),('edited',new)]:
        f=record['fragments']['intact']
        other=wrong(f)
        candidate,effort=binding(other,data)
        evidence[name]=[other,candidate,effort]
        raw[name+'_topology']=code(candidate)
        for key,g in record['trees'].items():
            raw[name+'_'+key]=code(g)
    answer=deploy(raw,data,new_goals(h),law)
    for name in ('first','edited'):
        check(answer['outputs'][name+'_intact']==answer['outputs'][name+'_restore'])
    return dict(group=h,kind=k,tests=8,alternatives=evidence,**answer)


if __name__=='__main__':
    def load(file):
        return {(r['group'],r['kind']):r for r in map(json.loads,(ROOT/file).read_text().splitlines())}
    orig,edit=map(load,('reuse.jsonl','extended.jsonl'))
    for h in map(int,sys.argv[1:]):
        check(h in GROUPS)
        path=TMP/f'safe{h}.jsonl'
        if not path.exists():
            records=[]
            for k in ('return','spend','keep','flip'):
                t,c=process_time(),resource.getrusage(-1).ru_utime
                r=orig[h,k]
                x=compare(r,[r.get('related',r['independent']),edit[h,k]['reuse']])
                x.update(cpu=process_time()-t,child=resource.getrusage(-1).ru_utime-c)
                records.append(x)
            commit_once(path,b''.join(canonical(r)+b'\n' for r in records))
        print(h,flush=True)
