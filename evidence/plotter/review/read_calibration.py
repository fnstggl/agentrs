"""Verify offline search logs and universal calibration without consulting devices."""
from pathlib import Path
from itertools import permutations,product
from functools import lru_cache
import argparse
import math
import numpy as np
if __package__:
    from . import read_math as m
else:
    import read_math as m
check=m.check


def one_order():
    # Normalize X. Enumerate all possible on-line prefixes and all 42 first off-line values.
    choices=[]
    labels=[]
    for k in range(1,7):
        for earlier in permutations([14,21,28,35,42],k-1):
            for first in range(1,49):
                if first%7:
                    choices.append([7,*earlier,first,*([7]*(6-k))])
                    labels.append(k)
    options=np.array(choices)
    suffix=np.array(labels)
    failures=[]
    for mode in (2,3):
        response=m.signals(mode,options[:,m.BASIS])
        check(np.all(response[:,13]==3-mode),'law')
        where=[m.line_choice(line) for line in response]
        check(np.array_equal(where,suffix),'basis')
        trial=m.BASIS[:27]+[5]*5
        wrong=m.signals(mode,options[:,trial])
        for q in range(len(choices)):
            if suffix[q]==6 and m.line_choice(wrong[q])!=6:
                failures.append(dict(mode=mode,prefix=choices[q][:6],reported=m.line_choice(wrong[q])))
                break
        for key in range(1,7):
            attempt=m.signals(mode,options[:,[0]*20+[key]+[0]*11])
            expected=(suffix>key)
            check(np.all((attempt[:,20]==expected)|(suffix<key)),'separate line')
    return dict(tests=2*len(choices),bad_filler=failures)


@lru_cache(maxsize=1)
def positions():
    # Endpoint is a linear combination indexed by four prefix multiplicities modulo seven.
    pairs=list(permutations([q for q in range(1,49) if q not in (1,7)],2))
    values=np.array([[7,1,x,y] for x,y in pairs],dtype=np.int16)
    coefficients=np.array(list(product(range(7),repeat=4)),dtype=np.int16)
    return (7*((coefficients@(values//7).T)%7)+(coefficients@values.T)%7).astype('u1')


def encode(word,mode):
    prefix=np.eye(4,dtype=int)[word].cumsum(axis=0)%7
    all_positions=positions()[prefix@[343,49,7,1]]
    visits=np.zeros((49,2070),dtype='u1')
    visits[0]=1
    choices=np.arange(2070)
    signature=np.zeros(2070,dtype=np.uint32)
    for coordinate in all_positions:
        earlier=visits[coordinate,choices]
        signature=(signature<<1)+(earlier!=0 if mode==2 else earlier%2)
        visits[coordinate,choices]+=1
    return signature


def replay(mode):
    # The standard 32-bit MT streams share the single-word seed initialization.
    seed=91582+mode
    random=np.random.RandomState(seed).randint(0,2**32,size=400000,dtype=np.uint32)
    stream=iter(map(int,random))
    best=2071
    tested=0
    log=[]
    for _ in range(24):
        current=[next(stream)%4 for j in range(32)]
        loss=2071
        for step in range(2500):
            candidate=current[:]
            variant=next(stream)%10
            i=next(stream)%32
            j=next(stream)%32
            if variant<2:
                candidate[i],candidate[j]=candidate[j],candidate[i]
            elif variant==2:
                a,b=sorted((i,j))
                candidate[a:b+1]=candidate[a:b+1][::-1]
            else:
                candidate[i]=(candidate[i]+1+next(stream)%3)%4
                if variant==3:
                    candidate[j]=next(stream)%4
            code=encode(candidate,mode)
            tested+=1
            cost=2070-len(np.unique(code))
            if cost<best:
                best=cost
                script=''.join('XYAB'[v] for v in candidate)
                log.append([mode,seed,tested,best,script])
                if cost==0:
                    table,digest=m.index(mode)
                    check(script==m.SCRIPTS[mode] and list(table)==code.tolist(),'winning design')
                    return dict(log=log,tests=tested,assignments=2070*tested,sha=digest,
                                steps=32*2070*tested)
            if cost<=loss or math.exp((loss-cost)/math.exp(2.3-5*step/2500))>(next(stream)+.5)/2**32:
                current=candidate
                loss=cost
    raise ValueError('no solution')


def run(root):
    maps=[m.conversion(a,b) for a,b in permutations(range(1,49),2) if m.basis(a,b)]
    check(len(maps)==len(set(maps))==2016 and all(sorted(p)==list(range(49)) for p in maps),
          'linear automorphisms')
    report=dict(aliases=len(maps),basis=one_order())
    observed={2:[],3:[]}
    cpu={2:0.,3:0.}
    end={}
    for row in (root/'design.txt').read_text().splitlines():
        fields=row.split()
        closing=fields[0]=='end'
        mode=int(fields[int(closing)])
        elapsed=float(fields[-1])
        check(math.isfinite(elapsed) and elapsed>=cpu[mode] and mode not in end,'clock')
        cpu[mode]=elapsed
        if closing:
            end[mode]=int(fields[2])
        else:
            observed[mode].append([*map(int,fields[:4]),fields[4]])
    for mode in (2,3):
        computed=replay(mode)
        check(computed['log']==observed[mode] and computed['tests']==end[mode],'offline chronology')
        report[str(mode)]=dict(computed,cpu=cpu[mode])
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(m.canonical(run(ap.parse_args().root)).decode())
