"""Finite combinatorial checks on full-behavior identification before 16 purchases."""
from collections import Counter
from itertools import permutations
import json
from math import comb,factorial


def orbit_totals(ordered,multiplicities):
    # Burnside's lemma. A fixed unordered pair can also be one transposition.
    sizes=[]
    for n in range(1,25):
        total=sum(freq*(f*(f-1) if ordered else comb(f,2)+t)**n
                  for (f,t),freq in multiplicities.items())
        assert total%factorial(8)==0
        sizes.append(total//factorial(8))
    return sizes


def two_types(ordered,a,b,long):
    result=[]
    for x,y in ((a,b),(b,a)):
        for d,e in (((8,8),(4,8),(8,4)) if long else ((1,1),(1,2),(2,1))):
            if ordered:
                # Prefix of s copies of x takes s+1 ticks if nonempty,
                # then repeating with duration d releases x at s+d,s+2d.
                s=12 if long else 0
                prior={x[0]:s+d,x[1]:s+2*d}
                cost=max(prior.get(y[0],0)+e,prior.get(y[1],0))+e
                result.append(max(cost,s+2*d))
            else:
                first=(24 if long else 0)+2*d
                result.append(first+2*e if set(x)&set(y) else max(first,2*e))
    return result


def run():
    perms=Counter()
    for p in permutations(range(8)):
        f=sum(i==v for i,v in enumerate(p))
        t=sum(i<v and p[v]==i for i,v in enumerate(p))
        perms[f,t]+=1
    labeled=28**24
    disconnected=sum((comb(8,j)//(2 if j==4 else 1))*(28-j*(8-j))**24
                     for j in range(1,5))
    small=sum(comb(28,k)*sum((-1)**t*comb(k,t)*(k-t)**24 for t in range(k+1))
              for k in range(1,13))
    twins=8*comb(7,2)*(18**24-2*17**24+16**24)
    recovered=73**14*factorial(8)
    signatures={}
    for ordered,key in [(False,'Coupled'),(True,'Handoff')]:
        result={}
        for b in ((2,3),(0,2),(2,1),(2,0),(1,2),(0,1),(1,0)):
            result[str(b)]=[two_types(ordered,(0,1),b,False),two_types(ordered,(0,1),b,True)]
        for i in range(2):
            assert len(set(tuple(z[i]) for z in result.values()))==(7 if ordered else 2)
        signatures[key]=result
    return dict(Coupled=dict(orbits=orbit_totals(False,perms),denominator=labeled,
                            disconnected=disconnected,occupancy=small,twins=twins,good=recovered,
                            maximum=(disconnected+small+twins+recovered)/labeled),
                Handoff=dict(orbits=orbit_totals(True,perms),denominator=56**24,
                             maximum=145**14*factorial(8)/56**24),
                signatures=signatures)


if __name__=='__main__':
    print(json.dumps(run(),separators=(',',':'),sort_keys=True))
