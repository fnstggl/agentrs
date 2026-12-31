"""Finite reductions and constructive witnesses for the span identification problem."""
from collections import Counter,deque
from itertools import combinations,permutations,product
from math import log,perm,sqrt
from random import Random
import json
if __package__:
    from . import identify as p
else:
    import identify as p

S,C = 'Sequence','Concurrent'
U = 4095
BASE = tuple(range(9))


def check(condition):
    if not condition:
        raise ValueError('failed span identity')


def count(n):
    return dict(orders=n,actions=26*n,resets=n,fields=96*n,commits=8*n,values=16*n,
                requests=n,replies=8*n)


def flags(w,t):
    return sum((t>>w[2*k]&1 and not (t>>w[2*k+1]&1))<<k
               for k in range(4)) + ((t>>w[8]&1)<<4)


def symbols(k,w,word,flip=0):
    """Direct suffix matching. A gap may be empty."""
    if k not in (S,C):
        return [(t>>w[8]&1)^flip for t in word]
    v = [flags(w,t) for t in word]
    def starts(end,begin,stop):
        return [i for i in range(end) if v[i]&begin and not any(z&stop for z in v[i+1:end])]
    marks = []
    for j,t in enumerate(v):
        right = starts(j,4,8)
        left = bool(starts(j,1,2)) if k==C else any(starts(i,1,2) for i in right)
        marks.append(int(bool(t&16 and right and left))^flip)
    return marks


def step(mode,state,v):
    left,right = state
    report = int(bool(v&16) and right and (left or mode==S))
    u = bool(v&1) or (left and not v&2)
    z = (bool(v&4) and (left or mode==C)) or (right and not v&8)
    return (u,z),report


def run(k,w,word):
    state = (False,False)
    out = []
    for t in word:
        state,v = step(k,state,flags(w,t))
        out.append(v)
    return state,out


def field(v):
    return sum(1<<(2*k) for k in range(5) if v>>k&1)


def states(k):
    # Equal elapsed times, including a zero to realize the empty residual.
    reps = [[0,0],[0,1],[1,4],([1,6] if k==S else [0,4])]
    seen = {}
    for s in reps:
        w = list(map(field,s))
        q = run(k,BASE,w)[0]
        for v in range(32):
            example = w+[field(v)]
            check(run(k,BASE,example)[1]==symbols(k,BASE,example))
        seen[q] = w
    check(len(seen)==4)
    out = []
    for a,b in combinations(seen,2):
        suffix = next(test for test in [[256],[16,256],[1,256],[16+64,256]]
                      if symbols(k,BASE,seen[a]+test)[2:]!=symbols(k,BASE,seen[b]+test)[2:])
        out.append([seen[a],seen[b],suffix])
    return out


def shortest(a,b):
    """Breadth-first product over the full 4096 letters. Pad after separation."""
    k,w = a
    h,u = b
    letters = {}
    for t in range(4096):
        letters.setdefault((flags(w,t),flags(u,t)),t)
    start = ((False,False),)*2
    queue = deque([(start,[])])
    seen = {start}
    while queue:
        (left,right),prefix = queue.popleft()
        for (x,y),t in letters.items():
            f,v = step(k,left,x)
            g,z = step(h,right,y)
            if v!=z:
                word = prefix+[t]+[0]*(7-len(prefix))
                aa,bb = symbols(k,w,word),symbols(h,u,word)
                check(aa!=bb and aa[:len(prefix)]==bb[:len(prefix)])
                return dict(line=len(prefix)+1,word=word,left=aa,right=bb)
            if (f,g) not in seen:
                seen.add((f,g))
                queue.append(((f,g),prefix+[t]))
    return None


def distinguish():
    swapped = BASE[4:8]+BASE[:4]+BASE[8:]
    flipped = (0,1,3,2,4,5,6,7,8)
    routed = (0,5,2,3,4,1,6,7,8)
    cases = [('law',S,C,BASE,2),('branches',S,S,swapped,3),
             ('symmetric',C,C,swapped,None),('pairing',C,C,routed,3),
             ('B_sequence',S,S,flipped,4),('B_concurrent',C,C,flipped,3)]
    d = {}
    for name,f,g,w,n in cases:
        item = shortest((f,BASE),(g,w))
        check(item is None if n is None else item['line']==n)
        d[name] = dict(first=f,second=g,assignment=w,example=item)
    return d


def line_pair(mode,ax,cx,ay,cy,bx,dx,by,dy):
    v = int(ax)+2*bx+4*cx+8*dx
    u = int(ay)+2*by+4*cy+8*dy
    state = (False,False)
    answers = []
    for t in (v,v,u,u):
        state,_ = step(mode,state,t)
        state,value = step(mode,state,16)
        answers.append(value)
    return answers


def local():
    cases = 0
    for ax,ay in ((0,0),(0,1),(1,0)):
        for cx,cy in ((0,0),(0,1),(1,0)):
            for guards in product(range(2),repeat=4):
                x,u,y,v = line_pair(S,ax,cx,ay,cy,*guards)
                check(x==0 and u==ax*cx and ((not y and v)==bool(ay*cy)))
                x,u,y,v = line_pair(C,ax,cx,ay,cy,*guards)
                check(x==u==ax*cx and y==v and y>=ay*cy and y<=(ax+ay)*(cx+cy))
                cases += 1
    return cases


def covering():
    rows = p.COVER
    blocks = rows+tuple(U^r for r in rows)
    check(len(set(blocks))==22 and all(x.bit_count()==6 for x in blocks))
    check(all((x^y).bit_count()==6 for x,y in combinations(rows,2)))
    freq = {}
    for n in (2,3,4):
        freq[n] = Counter(sum(m&k==k for m in blocks)
                          for k in (sum(1<<j for j in s) for s in combinations(range(12),n)))
    check(freq[2]=={5:66} and freq[3]=={2:220} and set(freq[4])=={0,1})
    # Factor out all guard and E choices. For each ordered placement of
    # the four start literals, include every subset of spurious cross hits.
    placements = Counter()
    extras = Counter()
    for a,b,c,d in permutations(range(12),4):
        def first(m):
            return bool(m>>a&1 and not m>>b&1)
        def second(m):
            return bool(m>>c&1 and not m>>d&1)
        good = {m for m in blocks if first(m) and second(m)}
        cross = [x^U for x in rows if (first(x) and second(x^U)) or (first(x^U) and second(x))]
        check(1<=len(good)<=2 and len(cross)==len(good))
        placements[len(good)] += 1
        for flag in range(1<<len(cross)):
            fake = {v for i,v in enumerate(cross) if flag>>i&1}
            bills = []
            def query(role,word):
                bills.append(role)
                x = word[0]
                if role=='singleton':
                    return [0,int(x in good)]+[0]*6
                check(word==p.cover(x))
                positive = int((x^U) in good|fake)
                return [0,int(x in good)]*2+[0,positive]*2
            cls,w = p.witness(query)
            check(cls==C and w in good and len(bills)<=13)
            extras[bills.count('singleton')] += 1
    return dict(blocks=rows,intersections=freq,conjunctions=placements,guard_supersets=extras,
                local_patterns=local())


def starts():
    # Relabel the six set and six clear flags by positions within their
    # respective lists. Both orderings of positive and negative start roles.
    w = 63
    occurrences = Counter()
    rng = Random(418)
    for (a,c),(b,d) in product(permutations(range(6),2),permutations(range(6,12),2)):
        for e in set(range(12))-{a,b,c,d}:
            i,j,k,l = rng.sample(sorted(set(range(12))-{a,b,c,d,e}),4)
            f = [a,b,i,j,c,d,k,l,e]
            for law in (S,C):
                rows = []
                def probe(role,word):
                    rows.append(role)
                    return symbols(law,f,word)
                actual = p.start_pair(probe,law,w)
                answer = (a,b,c,d,e) if law==S or a<c else (c,d,a,b,e)
                check(actual==answer and len(rows)<=(12 if law==S else 11))
                occurrences[law] += 1
    return occurrences


def guards():
    codes = [sum((r>>i&1)<<j for j,r in enumerate(p.CUTS)) for i in range(7)]
    check(len({a&~b for a,b in permutations(codes,2)})==42)
    start = (0,1,2,3,4)
    n = 0
    for i,j,k,l in permutations(range(5,12),4):
        f = (0,1,i,j,2,3,k,l,4)
        for law in (S,C):
            probe = lambda role,x:symbols(law,f,x)
            D = p.guard(probe,law,start)
            B = p.guard(probe,law,start,D)
            check(D==(k,l) and B==(i,j))
            n += 1
    return dict(cuts=p.CUTS,codes=codes,placements=n)


def sample():
    rng = Random(17173)
    trials = Counter()
    for i in range(300):
        f = rng.sample(range(12),9)
        law = ('Rewire',C,S)[i%3]
        flip = i%2
        d = p.probe(lambda x:symbols(law,f,x,flip))
        proof = d['proof']
        answer = proof['assignment']
        if law==C and f[4]<f[0]:
            f = f[4:8]+f[:4]+f[8:]
        check(answer==f if law!= 'Rewire' else answer[8]==f[8])
        check(proof['flip']==flip and proof['solved']<={'Rewire':3,S:31,C:32}[law])
        check(len(d['x'])==len(d['y'])==len(d['events'])==32)
        for j,v in enumerate(d['events']):
            check(v['order']==d['x'][j] and v['prefix']==p.digest([d['x'][:j],d['y'][:j]]))
        check(p.fit(d['x'],d['y'])==proof)
        trials[law] += 1
    return trials


def result():
    count_s = perm(12,9)
    return dict(Sequence=count_s,Concurrent=count_s//2,static=12,
        total_signed=2*(count_s+count_s//2+12),prices={i:count(i) for i in (1,2,3,13,16,31,32)},
        hoeffding_8=sqrt(2*log(2*50000/.05)/8),residuals={k:states(k) for k in (S,C)},
        witnesses=distinguish(),covering=covering(),starts=starts(),guards=guards(),synthetic=sample())


if __name__=='__main__':
    print(json.dumps(result(),sort_keys=True,separators=(',',':')))
