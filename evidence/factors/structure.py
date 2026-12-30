"""Post-hoc localization only. No held label enters a fitted graph."""
from collections import defaultdict
from grade import world, exact, tape, score, Program, check
from pathlib import Path
import json, sys


def tables(raw):
    obj=json.loads(raw)
    return [x[2] for x in obj['nodes'] if x[0]=='gather'][:-1]


def cells(raw,w):
    a=Program.load(raw)
    s=a.initial
    for x in map(int,w):
        s,_=a.step(s,x)
        yield s


def reestimate(raw,rows):
    obj=json.loads(raw)
    assert obj['nodes'][-1][0]=='gather'
    table=obj['nodes'][-1][2]
    counts=[[0,0] for _ in table]
    freq=[0,0]
    for w,y in rows:
        for s,bit in zip(cells(raw,w),map(int,y),strict=True):
            at=0
            for state,t in zip(s,tables(raw),strict=True):
                at=at*(len(t)//6)+state
            counts[at][bit]+=1
            freq[bit]+=1
    table[:]=[int(b>a if a!=b else freq[1]>freq[0]) for a,b in counts]
    return json.dumps(obj),sum(min(z) for z in counts)


def audit(r):
    i,k,raw=r['id'],r['kind'],r['raw']
    f=world(i,k)[2]
    qs=tape(47917*i+701,128,24)
    truth=list(map(f,qs))
    count=defaultdict(lambda:[0,0])
    example={}
    first=None
    for w,y in zip(qs,truth):
        for t,(s,b) in enumerate(zip(cells(raw['eight'],w),y,strict=True)):
            count[s][int(b)]+=1
            if first is None and (s,str(1-int(b))) in example:
                first=[s,example[s,str(1-int(b))],w[:t+1]]
            example[s,b]=w[:t+1]
    result={'id':i,'kind':k,'same':tables(raw['eight'])==tables(raw['live']),
            'changed_count':len(tables(raw['eight']))!=len(tables(raw['live'])),
            'oracle_errors':sum(min(z) for z in count.values()),'first_collision':first}
    def grade(name,n,obj):
        return score((i,k,name,n,obj,r['data'],qs,truth))[-1]
    result['true8']=grade('actual',8,raw['eight'])
    for n in [16,32]:
        obj,conflicts=reestimate(raw['eight'],r['data'][:n])
        result[n]={'training_errors':conflicts,'refit':grade('old-repaired',n,obj)}
    return result


if __name__=='__main__':
    for line in open(sys.argv[1]):
        r=json.loads(line)
        if 'id' in r:
            print(json.dumps(audit(r)),flush=True)
