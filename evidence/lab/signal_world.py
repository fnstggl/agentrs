"""Black-box terminal sensor. Only strings of button presses can be submitted."""
from random import Random

def host(h,i,kind):
    r=Random(h*73931+i)
    def circuit():
        # Each press may set, clear, toggle or preserve a bit in each channel.
        while True:
            c=tuple(r.randrange(4) for _ in range(4))
            if 1 in c and 2 in c:
                return c
    a,b,c=circuit(),circuit(),circuit()
    def answer(word):
        x=y=z=0
        for u in word:
            x=(x,1,0,1-x)[a[u]]
            y=(y,1,0,1-y)[b[u]]
            z=(z,1,0,1-z)[c[u]]
        if kind=='keep': return x
        if kind=='invert': return 1-x
        if kind=='practice': return x | y if i%2 else x & y
        if kind=='inhibit': return x & (1-y)
        if kind=='unequal': return int(x!=y)
        if kind=='switch': return x if z else y
        raise ValueError(kind)
    return answer

def words(h,i):
    r=Random(1137181*h+37*i)
    seen=set()
    def sample(n,lo,hi):
        result=[]
        while len(result)<n:
            w=tuple(r.randrange(4) for _ in range(r.randint(lo,hi)))
            if w not in seen:
                result.append(w)
                seen.add(w)
        return result
    return sample(8,2,7),sample(48,3,9),sample(16,4,10),sample(96,11,24)
