"""Executable collisions and short-query information checks on artificial wirings."""
from fractions import Fraction
from itertools import combinations
from collections import Counter
import json
import sys
import time
if __package__:
    from . import posterior_limits as m
else:
    import posterior_limits as m

MATCHINGS=[(1,0,3,2),(2,3,0,1),(3,2,1,0)]


def pulse(rows,law,x):
    assert 0<=x<=4095 and len(rows)==12
    older=current=x
    seen=[]
    for t in range(5):
        prior=older if law=='Lag' else current
        value=sum((int(((prior>>a)&1)+((current>>b)&1)+((current>>c)&1)>=2)<<j)
                  for j,(a,b,c) in enumerate(rows))
        if law!='Once' or t==0:
            older,current=current,value
        seen.append(current)
    return seen


def block_rows(partner):
    return [tuple(range(3*partner[i//3],3*partner[i//3]+3)) for i in range(12)]


def local_rows(site):
    return [(3,site,4),(3,4,5),(4,3,5),(4,5,1),(3,1,5),(3,2,1)]+[(0,1,2)]*6


def check_rows(rows):
    assert len(rows)==12 and all(len(r)==len(set(r))==3 and i not in r and set(r)<=set(range(12))
                                for i,r in enumerate(rows))


def table(rows,law):
    check_rows(rows)
    return [pulse(rows,law,x) for x in range(4096)]


def projection(x):
    return sum(7<<(3*i) for i in range(4) if ((x>>(3*i))&7).bit_count()>=2)


def block_test():
    # Every matching has the same observed table, across both laws.
    observed=[projection(x) for x in range(4096)]
    boards=[]
    for p in MATCHINGS:
        rows=block_rows(p)
        seq=table(rows,'Relay')
        assert seq==table(rows,'Lag')
        assert [w[1] for w in seq]==observed
        assert all(a==c==e and b==d for a,b,c,d,e in seq)
        boards.append([w[2] for w in seq])
    bit=board=compatible=exact=0
    for u,v,w in zip(*boards):
        vote=m.majority(u,v,w)
        bit+=sum((i^vote).bit_count() for i in (u,v,w))
        board+=max(Counter((u,v,w)).values())
        compatible+=sum((i^u).bit_count() for i in (u,v,w))
        exact+=sum(i==u for i in (u,v,w))
    denom=4096*3
    assert (bit,board,compatible,exact)==(denom*3,denom*13//24,denom*4,denom//2)
    return dict(matchings=MATCHINGS,oracle_size=len(set(observed)),
                best_bit=1-bit/(12*denom),best_board=board/denom,
                single_matching_bit=1-compatible/(12*denom),single_matching_board=exact/denom)


def local_test():
    u,v=[table(local_rows(a),'Lag') for a in (1,2)]
    assert all(p[1]==q[1] for p,q in zip(u,v))
    assert u[10][2]==4041 and v[10][2]==8
    assert v[11][1]==v[14][1] and v[11][2]!=v[14][2]
    gaps=[sum((p[t]^q[t]).bit_count() for p,q in zip(u,v)) for t in (2,4)]
    # Event with an equally likely exchange preserving all two-pulse reports.
    event=Fraction(8,9)*Fraction(9,11)**9*Fraction(84+36//9,165**2)
    return dict(edited_site=0,alternatives=[local_rows(i) for i in (1,2)],
                common_load_10=[u[10],v[10]],second_device_loads_11_14=[v[11],v[14]],
                gap_bits_at_3_5=gaps,equal_pair_ceiling=1-sum(gaps)/(4096*12*4),
                exchange_probability=str(event),binding_error_floor=float(event/2))


def sign_test():
    # No repeats. A perfect first-half match can lose its complement at an
    # exact second-half anti-match. Actual display inversion is one.
    first=[0,4095]+[1<<i for i in range(12)]+[4094,4093]
    second=[(i<<8)+15 for i in range(16)]
    assert len(set(first+second))==32
    rules=[tuple([j for j in range(4) if j!=i][:3]) for i in range(12)]
    alt=[tuple([j for j in range(4,8) if j!=i][:3]) for i in range(12)]
    for f in (rules,alt):
        check_rows(f)
    for law in m.RULES:
        err=[(pulse(rules,law,x)[1]^pulse(alt,law,x)[1]^4095).bit_count() for x in first+second]
        assert err==[12]*16+[0]*16
    return dict(orders=first+second,raw_errors=[192,192],flipped_errors=[0,192],
                head_at_16_32=[1,0])


def signature(t):
    return sum(1<<j for j,x in enumerate(m.PALEY) if sum((x>>i)&1 for i in t)>=2)


def once_test():
    ids=[signature(t) for t in m.TRIPLES]
    distance=Counter((i^j).bit_count() for i,j in combinations(ids,2))
    assert min(distance)==2 and len(set(i%1024 for i in ids))==220
    return dict(balanced_masks=m.PALEY,triples=len(ids),distances=distance,
                once_or_relay_bindings=165**12,lag_bindings=495**12)


if __name__=='__main__':
    start=time.process_time()
    print(json.dumps(dict(block=block_test(),local=local_test(),once=once_test(),calibration=sign_test()),
                     sort_keys=True,separators=(',',':')))
    print('CPU seconds',time.process_time()-start,file=sys.stderr)
