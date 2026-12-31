"""Controlled developmental witnesses. All privileged inputs stay on this side."""
from pathlib import Path
from itertools import combinations,product
from collections import Counter
import sys,time,resource
import numpy as np
from work.route import canonical,digest,commit_once
from lab.coating import build,counts,fit,predict,grade,check
from .host import detail,source,goals,port,charges,KINDS


def displace(tile,x,n=8):
    return tuple(sorted((n*((p//n+x//n)%n)+(p+x)%n) for p in tile))


def shape(tile,n=8):
    return min(displace(tile,x,n) for x in range(n*n))


def mirror(tile):
    return sorted(((-(i//8))%8)*8+(-i)%8 for i in tile)


def small():
    all_shapes = sorted(set(shape(t,4) for t in combinations(range(16),5)))
    check(16*len(all_shapes)==4368)
    results = {}
    for law in (1,2):
        records = []
        for t in all_shapes:
            shifts = [sum(1<<i for i in displace(t,x,4)) for x in range(16)]
            def q(x,y):
                a,b,c = shifts[0],shifts[x],shifts[y]
                return ((a|b|c).bit_count() if law==1 else 15-(a&b&c).bit_count())
            pairs = [(shifts[0]|m).bit_count() if law==1 else 10 for m in shifts]
            triples = [q(x,y) for x,y in product(range(16),repeat=2)]
            records.append([5]+pairs+triples)
        a = np.array(records,np.uint8)
        result = {}
        for length,stop in enumerate((1,17,273),1):
            h = Counter(row.tobytes() for row in a[:,:stop])
            result[str(length)] = dict(classes=len(h),histogram=sorted(Counter(h.values()).items()),
                                       table=digest(a[:,:stop].tobytes()))
        check(result['3']['classes']==len(all_shapes))
        results[str(law)] = result
    return results


def scale():
    values = {a:[((17+d)*a+4)//8-(17*a+4)//8 for d in range(18)] for a in range(9,24)}
    check(len(set(v[-1] for v in values.values()))==15)
    tied = []
    for a,b in combinations(values,2):
        for d,u in enumerate(values[a]):
            for e,v in enumerate(values[b]):
                if u==v:
                    check(d>=e)
                    if d==e:
                        tied.append(d)
    check(max(tied)*63<799)
    return dict(pairs=105,max_tied=max(tied),sum=799,step=[v[-1] for v in values.values()])


def unit(key):
    tile = source(key,'Single')[1]
    other = mirror(tile)
    def intersection(s,x,y):
        return len(set(s).intersection(displace(s,x),displace(s,y)))
    c = [intersection(tile,x,0) for x in range(64)]
    check(c==[intersection(other,x,0) for x in range(64)] and sum(c)==17**2)
    split = next(([0,x,y] for x,y in product(range(64),repeat=2)
                  if intersection(tile,x,y)!=intersection(other,x,y)),None)
    check((split is None)==(shape(tile)==shape(other)))
    w = split or [0,1,3]
    x = [[0],[0,0],[0,0,0],[0,1],[0,1,1],[0,1,2],w]
    q = goals(key)
    rows = {}
    for k in KINDS:
        spec = source(key,k)
        _,t,a,b,s = spec
        alt = k,other,a,b,s
        vm = build(k,t)
        raw = vm.dump()
        charges_static = len(vm.ops)+sum(len(r[2]) for r in vm.ops if r[0]=='gather')
        z = counts(raw,x+q)
        truth = []
        for j,line in enumerate(x+q):
            m,y = detail(spec,line)
            check(z[j]==m)
            truth.append(y)
        observed = [port(spec)(line) for line in x]
        check(observed==truth[:7] and counts(raw,x,True).tolist()==z[:7].tolist())
        check(predict(z,[b,a/8],s).tolist()==truth)
        check(not np.any(np.abs(-2*np.array(truth))<=1))
        wfit = fit(z[:7],observed)
        probe = [[detail(spec,line)[1],detail(alt,line)[1]] for line in (w,3*w)]
        if k in ('Single','Double') and split:
            check(probe[0][0]!=probe[0][1])
        # Repeat a site versus separate placements at fixed length.
        gap = abs(detail(spec,[0]*3)[1]-detail(spec,[0,1,2])[1])
        if k in ('Single','Double'):
            check(gap>2)
        rows[k] = dict(y=observed,gap=gap,reflection=probe,nodes=len(vm.ops),cells=len(vm.initial),
                       charge=charges_static,raw=len(raw),sha=digest(raw.encode()),
                       q=grade(predict(z[7:],wfit,s),truth[7:]),truth=digest(canonical(truth)))
    check(rows['Single']['y'][:1]==rows['Double']['y'][:1])
    check(rows['Single']['y'][:2]==rows['Offset']['y'][:2])
    stop = ('Keep',tile,16,7,1)
    baseline = counts(build('Keep').dump(),q)
    zero = predict(baseline,fit([],[]),1)
    check(zero.tolist()==[detail(stop,w)[1] for w in q])
    return dict(key=key,openings=x,bill=charges(x),split=split,disjoint=[i for i,n in enumerate(c) if not n],
                autocorrelation=c,cases=rows,stop=len(zero))


if __name__=='__main__':
    t = time.process_time()
    result = dict(small=small(),scale=scale(),rows=[unit(g) for g in range(71500,71508)])
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical(result)+b'\n')
    print(digest(canonical(result)),time.process_time()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(result['small'])
