"""Direct synthetic chart replay and checks of equivalence for every future input."""
from collections import Counter
from itertools import product
from math import factorial
import json
import random
import time
from swatches.review import rival as r


def vector(k):
    return [(k>>i)&1 for i in range(6)]


def show(mode,p,h,w):
    reference=None
    previous=None
    out=[]
    for i,key in enumerate(w):
        if mode in (0,1):
            value=i>mode and w[i-mode-1]==key
        else:
            z=vector(p[key])
            value=reference is not None and sum(a!=b for a,b in zip(reference,z))<=2
            if not value:
                reference=z
            elif mode==3:
                reference=[int(a+b+c>=2) for a,b,c in zip(reference,previous,z)]
            previous=z
        out.append(int(value)^h)
    return out


def all_inputs(m,p,q):
    # Enumerate every pair comparison in the physical six-bit chart.
    assert sorted(q)==list(range(64))
    for a,b in product(range(64),repeat=2):
        assert ((p[a]^p[b]).bit_count()<=2)==((q[a]^q[b]).bit_count()<=2)
    if m==3:
        # Matching after a coordinate permutation and translation also
        # preserves majority on every triple of possible values.
        origin=p[0]
        assert q[0]==0
        columns=[q[p.index(origin^(1<<i))] for i in range(6)]
        assert sorted(columns)==[1<<i for i in range(6)]
        for i,v in enumerate(p):
            assert q[i]==sum(k for k,b in zip(columns,vector(v^origin)) if b)


def shapes():
    # Canonical unordered geometry suffices because the tree splits by
    # answer classes and always receives one key per actual pattern.
    labels=dict.fromkeys(range(42),r.FULL)
    stages=[]
    for step in range(7):
        have=set()
        lengths=[]
        compared=[]
        batches=r.layouts(labels,short_first=(step==1))
        for j,(size,placements) in enumerate(batches):
            size+=10 if (step,j)==(0,2) else 5 if (step,j)==(1,0) else 0
            assert size<=32
            lengths.append(size)
            compared.append(len(placements))
            for anchor,i in placements:
                assert i not in have
                have.add(i)
                ok=(r.LARGE[i]^r.PAIRS[anchor]).bit_count()<=2
                labels[i]&=r.CONTAINS[anchor] if ok else r.FULL^r.CONTAINS[anchor]
                assert (labels[i]>>i)&1
            if step==1 and j==0:
                assert Counter(labels.values()).most_common(3)[0][1]==32
                assert sorted(Counter(labels.values()).values())==[4,6,32]
        stages.append(dict(lengths=lengths,tests=compared))
    for i,row in labels.items():
        assert row==(1<<i if i<35 else 127<<35)
    assert len(r.CODES)==len(set(r.CODES))==7
    assert sum(len(s['lengths']) for s in stages)==18
    return stages


def trial(p,m,h):
    start=time.process_time()
    log=r.active(lambda w:show(m,p,h,w))
    cpu_live=time.process_time()-start
    x,y=log['x'],log['y']
    assert x[:2]==r.OPEN and len(x)==len(y)==len(log['events'])==32
    assert log['work']['moves']==1088 and log['work']['readings']==1024
    for i,v in enumerate(log['events']):
        assert v['before']==r.digest([x[:i],y[:i],x[i]])
        assert len(x[i])==len(y[i])==32
    times=[cpu_live]
    snapshots=[]
    for n in (16,32):
        start=time.process_time()
        (kind,q),info=r.solve(x[:n],y[:n])
        times.append(time.process_time()-start)
        assert info['work']['moves']==34*n
        assert m==kind
        assert all(show(m,q,h,w)==z for w,z in zip(x[:n],y[:n]))
        if m<2:
            assert q==[]
        elif n==16:
            assert not info['complete']
            assert info['work']['star_tests']==194
            assert Counter(info['choices'])=={4:4,6:6,32:32}
        else:
            assert info['complete'] and info['work']['star_tests']==392
            all_inputs(m,p,q)
        snapshots.append([q,info])
    return [r.digest(log),r.digest(snapshots)],times


def chart(hidden):
    extended=[0,*r.PAIRS,*r.LARGE]
    assert len(set(extended))==64
    return [sum(t<<j for j,t in enumerate((z>>k)&1 for k in range(7) if k!=hidden))
            for z in extended]


def main():
    groups=[]
    clocks=[]
    for i in range(7+32):
        p=chart(i) if i<7 else random.Random(15031+i).sample(range(64),64)
        records=[]
        for m in (2,3):
            lock,cpu=trial(p,m,i%2)
            records.append(lock)
            clocks.append(cpu)
        groups.append(records)
    for mode,h in product((0,1),(0,1)):
        trial(None,mode,h)
    result=dict(cases=len(clocks),controls=4,compared_pairs=len(clocks)*4096,
        majority_isometries=len(groups),first_deadline_alternatives=factorial(4)*factorial(6)*factorial(32),
        stages=shapes(),max_cpu=list(map(max,zip(*clocks))),locks=r.digest(groups))
    print(json.dumps(result,separators=(',',':'),sort_keys=True))


if __name__=='__main__':
    main()
