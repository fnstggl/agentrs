"""Prior-only limits for fixed and variable residency simulations. No panel inputs."""
from itertools import combinations, product
from math import comb, log2
import json


def trace(word,sizes,c,recent):
    queue=[]
    out=[]
    for key in word:
        hit=key in queue
        out.append(int(hit))
        if not hit or recent:
            if hit:
                queue.remove(key)
            queue.append(key)
            while sum(sizes[i] for i in queue)>c:
                queue.pop(0)
    return tuple(out)


def intervals(word,y,recent):
    """Compile observed plain hit bits into distinct-subset inequalities."""
    if len(word)!=len(y):
        raise ValueError('length')
    recent_first=[]
    constraints=[]
    for key,answer in zip(word,y):
        if type(answer) is not int or answer not in (0,1):
            raise ValueError('bit')
        if key in recent_first:
            group=tuple(recent_first[:recent_first.index(key)+1])
            if len(group)<3:
                if not answer:
                    return None
            else:
                constraints.append((tuple(sorted(group)),answer))
        elif answer:
            return None
        if recent or not answer:
            if key in recent_first:
                recent_first.remove(key)
            recent_first.insert(0,key)
            recent_first=recent_first[:4]
    return constraints


def capacities(word,y,sizes,recent):
    terms=intervals(word,y,recent)
    if terms is None:
        return ()
    lo=16
    hi=18
    for indices,hit in terms:
        total=sum(sizes[x] for x in indices)
        if hit:
            lo=max(lo,total)
        else:
            hi=min(hi,total-1)
    return tuple(range(lo,hi+1))


def signature(sizes):
    return tuple(max(16,min(19,sum(a))) for k in (3,4)
                 for a in combinations(sizes,k))


def distinct_words(n,w=(0,)):
    # Relabel by order of first appearance, deleting adjacent repetitions.
    if max(w)+n-len(w)<4:
        return
    if len(w)==n:
        yield w
        return
    for x in range(max(w)+2):
        if x!=w[-1]:
            yield from distinct_words(n,w+(x,))


def timing():
    out={}
    for n in (7,8):
        count=0
        left=[]
        for w in distinct_words(n):
            count+=1
            if all(trace(w,[s]*n,16,True)!=trace(w,[s]*n,16,False) for s in (4,5,8)):
                left.append(w)
        tied=[]
        for w in left:
            for s in product(range(4,9),repeat=max(w)+1):
                if all(trace(w,s,c,True)==trace(w,s,c,False) for c in (16,17,18)):
                    tied.append(dict(word=w,sizes=s))
                    break
            else:
                raise AssertionError('surviving candidate')
        out[n]=dict(words=count,uniform_size_survivors=tied)
    universal=(0,1,0,2,0,3,0,4,0)
    failures=0
    for s in product(range(4,9),repeat=5):
        for c in (16,17,18):
            x=trace(universal,s,c,True)
            y=trace(universal,s,c,False)
            failures+=int(x==y or sum(x)!=4)
    if failures:
        raise AssertionError('separator')
    return dict(search=out,universal=universal,exhaustive_settings=3*5**5)


def trace_limit():
    # A, B, C are possible resident counts 2..4, 2..3 and 3..4.
    # D and E are known counts 2 and either known 3 or known 4.
    a=b=c=d=e=1
    by_length=[b]
    for _ in range(13):
        a,b,c,d,e=max(a,c+d,e+b),max(a,d+e),max(a,e+b),b,a
        by_length.append(b)
    return dict(by_remaining_ticks=by_length,one_order=b,bits_max=log2(b))


def sparse():
    count=comb(20,3)
    out={}
    for n in (16,32):
        m=n-2
        out[n]=dict(untested_at_least=count-7*m,
                    exact_success_max=(1+7*m/3)/count,
                    hard_family_probability=count*2**17/5**20)
    return dict(conditional=out,free_orders_min=(count+6)//7,
                all_two_quality_min=1-sum(range(1,30,2))/(32*3*count))


def main():
    return dict(timing=timing(),possible_outputs=trace_limit(),sparse=sparse())


if __name__=='__main__':
    print(json.dumps(main(),sort_keys=True,separators=(',',':')))
