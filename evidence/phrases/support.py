"""Examiner only. Count compatibility of complete candidate matrices with the generative prior."""
from functools import lru_cache
from itertools import combinations
from random import Random
from .records import read,canonical,pack,commit_once,path,require,measure
from .grade import BUYERS


@lru_cache(40000)
def centers(a,b,c,d):
    if any((u^v).bit_count()>4 for u,v in combinations((a,b,c,d),2)):
        return 0
    # A common set must be exactly one swap away from a.
    s=0
    for i in range(24):
        if (a>>i)&1:
            minus=a^(1<<i)
            for j in range(24):
                if (a>>j)&1:
                    continue
                z=minus|(1<<j)
                if (b^z).bit_count()==(c^z).bit_count()==(d^z).bit_count()==2:
                    s+=1
    return s


@lru_cache(32000)
def covers(rows):
    if not rows:
        return (1,1)
    if any(r.bit_count()!=12 for r in rows):
        return (0,0)
    # Every block is a clique on the distance-at-most-four graph.
    chosen = None
    for i,u in enumerate(rows):
        group = [j for j,v in enumerate(rows) if j!=i and (u^v).bit_count()<=4]
        if len(group)<3:
            return (0,0)
        if chosen is None or len(group)<len(chosen[1]):
            chosen=i,group
    i,group = chosen
    partitions=mass=0
    for other in combinations(group,3):
        block = (i,*other)
        count = centers(*sorted(rows[j] for j in block))
        if count:
            p,n = covers(tuple(z for j,z in enumerate(rows) if j not in block))
            partitions+=p
            mass+=count*n
    return partitions,mass


def bits(a):
    return tuple(sum(x<<j for j,x in enumerate(row)) for row in a)


def check(g,rows):
    q=list(range(24))
    Random(g).shuffle(q)
    blocks = [sorted(rows[j] for j in q[i:i+4]) for i in range(0,24,4)]
    preserved=sum(bool(centers(*block)) for block in blocks)
    part,mass=covers(tuple(sorted(rows)))
    require(part<=mass and (part or preserved<6),'support')
    return (preserved,part,mass)


def inspect(b):
    ref = read('base-'+b)
    output = []
    for m in ('random','single','group','deep','rival'):
        for key,d in read(m+'-'+b).items():
            oracle=ref[key]['arms']['oracle']['spec']
            if 'matrix' not in oracle:
                continue
            true=bits(oracle['matrix'])
            for n,tag in [('16',''),('32','-cold')]:
                info = d['log'][n]
                values = []
                for flag,miss,code in info.get('bank',[]):
                    r = tuple(int(code[j:j+6],16) for j in range(0,len(code),6))
                    require(len(r)==24 and all(x.bit_count()==12 for x in r),'bank')
                    correct = int(true==r and flag==int(key[1]=='Optimal'))
                    values.append((int(not miss),correct,*check(key[0],r)))
                selected = d['arms'][m+tag]['spec']
                sm = check(key[0],bits(selected['matrix'])) if 'matrix' in selected else None
                if values:
                    require(sm==values[info['pick']][2:],'pick')
                output.append(dict(g=key[0],k=key[1],method=m,n=n,chosen=sm,truth=check(key[0],true),
                                   proposed=len(values),on_prior=sum(z[3]>0 for z in values),
                                   joint=sum(z[0] and z[3]>0 for z in values),
                                   exact=sum(z[1] for z in values),kept_blocks=sum(z[2] for z in values)))
    return output


if __name__=='__main__':
    result={}
    for b in BUYERS:
        x,cost = measure(inspect,b)
        print(b,cost,flush=True)
        result[b]=dict(rows=x,cost=cost)
    commit_once(path('support'),pack(result))
