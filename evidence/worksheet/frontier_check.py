"""Separate finite synthetic witness. No development groups or inverse imports."""
from collections import Counter
from itertools import combinations, permutations
from random import Random
import json

if __package__:
    from . import frontier
else:
    import frontier


PAIRS = tuple(permutations(range(8),2))


def answer(law,pairs,leaves,x,h):
    if law=="simple":
        return x[leaves[0]]
    j = 0
    while j<7:
        a,b = pairs[j]
        j = 2*j+1+int(x[a]>=(x if law=="current" else h)[b])
    return x[leaves[j-7]]


def fixture(seed):
    r = Random(seed)
    model = ("current",r.sample(PAIRS,7),r.sample(range(8),8))
    sheets = [[[c]*8 for _ in range(8)] for c in (0,3)]
    sheets += [[[r.randrange(4) for _ in range(8)] for _ in range(8)] for _ in range(14)]
    rows = []
    for book in sheets:
        history = [0]*8
        for x in book:
            rows.append((x,history,answer(*model,x,history)))
            history = [a or b for a,b in zip(x,history,strict=True)]
    return rows


def enumerate_named(rows,law,cap=1000000):
    # Explicitly choose every valid split of the remaining leaf set.
    # A subset may serve an assigned group of rows only if every row
    # has at least one matching term somewhere in that subset.
    supplied = (1<<len(rows))-1
    available = [sum((x[j]==y)<<i for i,(x,h,y) in enumerate(rows)) for j in range(8)]
    masks = [0]
    for col in available:
        masks += [v|col for v in masks]
    tests = [sum((x[a]<(x if law=="current" else h)[b])<<i for i,(x,h,_) in enumerate(rows))
             for a,b in PAIRS]
    halves = {s:[sum(1<<i for i in a) for a in combinations(
                  [b for b in range(8) if s>>b&1],s.bit_count()//2)]
              for s in range(256) if s.bit_count() in (2,4,8)}
    work = Counter()
    pairs = [None]*7
    leaves = [None]*8
    def visit(pos,subset,columns,used):
        if pos>=7:
            leaves[pos-7] = columns.bit_length()-1
            yield used
            return
        for i,test in enumerate(tests):
            if used>>i&1:
                continue
            yes,no = subset&test,subset&~test
            for left in halves[columns]:
                work["partitions"] += 1
                if work["partitions"]>cap:
                    raise ValueError("synthetic witness too large")
                right = columns^left
                if yes&~masks[left] or no&~masks[right]:
                    continue
                pairs[pos] = PAIRS[i]
                for allocated in visit(2*pos+1,yes,left,used|1<<i):
                    yield from visit(2*pos+2,no,right,allocated)
    hits = [(law,tuple(pairs),tuple(leaves)) for _ in visit(0,supplied,255,0)]
    return hits,work["partitions"]


def run():
    results = {}
    for seed in (681010,681011):
        rows = fixture(seed)
        simple = [j for j in range(8) if all(x[j]==v for x,h,v in rows)]
        if simple:
            raise ValueError("unexpected simple alias")
        current,c1 = enumerate_named(rows,"current")
        history,c2 = enumerate_named(rows,"history")
        if history or not current:
            raise ValueError("unexpected support")
        forecast = frontier.solve(current)
        stats = [0]*len(current)
        mode = 0
        for i in range(4**8):
            x = [(i>>(2*k))&3 for k in range(8)]
            candidates = [answer(*a,x,None) for a in current]
            votes = Counter(candidates)
            mode += max(votes.values())
            for j,v in enumerate(candidates):
                stats[j] += votes[v]
        d = 4**8*len(current)
        if max(stats)/d!=forecast["best"] or mode/d!=forecast["unrestricted"]:
            raise ValueError("dense mismatch")
        # Post hoc, one extra legal sheet can distinguish the three
        # current trees using two rows chosen before any new reply.
        distinction = []
        for a,b in combinations(current,2):
            witness = frontier.solve([a,b])["witness"]
            if witness and witness["sheet"][1] not in distinction:
                distinction.append(witness["sheet"][1])
        if len(distinction)>8:
            raise ValueError("query limit")
        sheet = distinction+[[0]*8]*(8-len(distinction))
        vectors = {tuple(answer(*m,x,None) for x in sheet) for m in current}
        if len(vectors)!=len(current):
            raise ValueError("not separated")
        results[seed] = dict(current=len(current),history=len(history),separator=distinction,
                             partitions=[c1,c2],totals=stats,unrestricted=mode,
                             denominator=d,forecast=forecast)
    return results


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
