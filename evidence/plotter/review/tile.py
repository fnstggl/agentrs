"""Orbit and short-script certificates for 7 by 7 displacement experiments."""
from itertools import permutations,product
from math import factorial,log2,log,exp,ceil
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from collections import Counter
import json

PATTERNS=('XAABABAYYYYYAXAAYBBXAYBXXYBBBAAX',
          'YBXXXAYBAAYAYXAXABBXXBBBAAABYXXB')
ALPHABET=tuple(range(1,49))


def add(x,y):
    return 7*((x//7+y//7)%7)+(x%7+y%7)%7


def contact(word,toggle):
    pos=0
    marks={0}
    bits=[]
    for u in word:
        pos=add(pos,u)
        hit=pos in marks
        bits.append(int(hit))
        if hit and toggle:
            marks.remove(pos)
        else:
            marks.add(pos)
    return tuple(bits)


def pairbook(toggle):
    pattern=PATTERNS[toggle]
    out={}
    for a,b in permutations(set(ALPHABET)-{1,7},2):
        vec=dict(X=7,Y=1,A=a,B=b)
        sig=contact([vec[j] for j in pattern],toggle)
        if sig in out:
            raise ValueError((a,b,out[sig]))
        out[sig]=(a,b)
    return out

# X is key 0. Blocks start with new candidates 1..5; key 6 is the fallback.
BASIS=(0,)*20+(1,2,3,3,4,4,4,5,2,2,2,2)
CUTS=(20,21,22,24,27,32)


def decode_basis(bits):
    mode=int(not bits[13])
    for j,(a,b) in enumerate(zip(CUTS,CUTS[1:]),1):
        if not any(bits[a:b]):
            return mode,j
    return mode,6


def check_basis():
    counts=Counter()
    line=(14,21,28,35,42)
    outside=tuple(v for v in ALPHABET if v%7)
    for j in range(1,7):
        for initial in permutations(line,j-1):
            # On j=6, the sixth key never enters the test.
            for point in outside if j<6 else (None,):
                code=(7,)+initial+((point,) if point else ())
                n=CUTS[min(j,5)]
                prefix=[code[i] for i in BASIS[:n]]
                for mode in (0,1):
                    output=contact(prefix,mode)
                    if decode_basis(output+(1,)*(32-n))!=(mode,j):
                        raise ValueError('first independent candidate')
                    counts[j]+=1
    return dict(counts)


def basis_image(a,b):
    if (a//7*(b%7)-b//7*(a%7))%7==0:
        raise ValueError('dependent')
    return [7*((i*(a//7)+j*(b//7))%7)+(i*a+j*b)%7
            for i,j in product(range(7),repeat=2)]


def avoid(script):
    """Exhibit a dictionary keeping both modes identical through a short word."""
    if len(script)>13:
        raise ValueError('short witnesses only')
    counts=Counter(script)
    split=max(0,len(counts)-7)
    two=[k for k,n in counts.items() if n==1][:split]
    one=[k for k in counts if k not in two]
    for offset in range(7):
        code={k:7+j for j,k in enumerate(one)}
        code.update({k:14+(j+offset)%7 for j,k in enumerate(two)})
        v=[code[k] for k in script]
        if contact(v,0)==contact(v,1):
            return code
    raise ArithmeticError('failed construction')


def next_state(toggle,m,c):
    # m marks in total. c=1 iff the cursor cell is marked.
    h=m-c
    if h:
        yield h,m-int(toggle),1-int(toggle)
    if h<48:
        yield 48-h,m+1,1


def response_count(toggle):
    states={(1,1):1}
    for _ in range(32):
        later=Counter()
        for (m,c),n in states.items():
            for _,s,d in next_state(toggle,m,c):
                later[s,d]+=n
        states=later
    return sum(states.values())


def lag_floor(toggle,features,ticks=56):
    @lru_cache(None)
    def bound(t,m,c):
        if t==ticks:
            return F(0)
        h=m-c
        unseen=max(0,min(h,48-h)-min(t,features))
        routes=[(n,bound(t+1,k,d)) for n,k,d in next_state(toggle,m,c)]
        fresh=1-F(min(t,7),35)
        return (fresh*(unseen+sum(n*v for n,v in routes))/48
                +(1-fresh)*min(v for n,v in routes))
    return bound(0,1,1)/ticks


def upper_tail(rate):
    # At most 716 errors in a 14336-bit fresh panel to reach .95.
    q=716/14336
    return exp(-256*(q*log(q/rate)+(1-q)*log((1-q)/(1-rate))))


def main():
    group=48*42
    worlds=factorial(48)//group
    same_inverse=(2**24)*factorial(24)//group
    examples={}
    for mode,name in enumerate(('Paint','Toggle')):
        book=pairbook(mode)
        if len(book)!=2070 or len(PATTERNS[mode])!=32:
            raise AssertionError('pair calibration')
        digest=sha256()
        for answer,pair in sorted(book.items()):
            digest.update(bytes(answer+pair))
        count=response_count(mode)
        loss=[float(lag_floor(mode,j)) for j in (1,2)]
        examples[name]=dict(signatures=len(book),ordered_digest=digest.hexdigest(),
                 possible_words=count,bits_upper=log2(count),
                 order_count_lower=2+ceil(log2(worlds)/log2(count)),
                 lag_error_floor=loss,lag_panel_target_upper=[upper_tail(e) for e in loss])
    return dict(group_order=group,per_mode_sign=worlds,behavior_bits=log2(worlds),
                total_behaviors=4*worlds+4,classes_per_inverse_matching=same_inverse,
                basis_cases=check_basis(),laws=examples,
                one=dict(orders_to_decode=26,unseen_at_16=20,
                         equal_likelihood_at_16=factorial(20),membership_tests=23*2070))


if __name__=='__main__':
    print(json.dumps(main(),sort_keys=True,separators=(',',':')))
