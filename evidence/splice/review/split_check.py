"""Independent, offline checks of information loss in a fixed transition table."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from splice.review.paired_check import source

ROOT = Path("splice")
LAWS = ("iid3","iid4","copy")
A = 3
KINDS = ("early","late","preserve","joint")


def need(ok,message):
    if not ok:
        raise ValueError(message)


def fingerprint(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":"),
                             allow_nan=False).encode()).hexdigest()


def table(case,j):
    code,w,total = case["results"][j]["picks"]["prior-project"]
    op = [int(x,16) for x in code]
    need(0 <= w <= total and len(op) in (3,6,9,12) and max(op)<len(op)//A,"base code")
    reachable = [0]
    for u in reachable:
        for v in op[A*u:A*(u+1)]:
            if v not in reachable:
                reachable.append(v)
    need(len(reachable)*A == len(op),"unreachable edge source")
    return op


def path(op,word):
    pos,arc = 0,[]
    for x in word:
        arc.append(A*pos+x)
        pos = op[arc[-1]]
    return tuple(arc)


def refit(features, paid, truth):
    result = []
    for m in (16,32):
        votes = defaultdict(list)
        for z,(_,y) in zip(features[:m],paid[:m],strict=True):
            votes[z].append(y)
        default = int(sum(y for _,y in paid[:m]) > m//2)
        def predict(z):
            ys = votes.get(z)
            return int(2*sum(ys)>len(ys)) if ys else default
        result.append(sum(predict(z)==y for z,y in zip(features[32:],truth,strict=True)))
    return result


def add(x,y):
    return tuple(i+j for i,j in zip(x,y,strict=True))


def sub(x,y):
    return tuple(i-j for i,j in zip(x,y,strict=True))


EMPTY = (0,)*6


def total(vectors):
    return tuple(map(sum,zip(*vectors))) if vectors else EMPTY


def tally(classes, paid, truth):
    # Counts of 0 and 1 for early, added and target words.
    counts = defaultdict(lambda:[0]*6)
    for i,(z,y) in enumerate(zip(classes,[v for w,v in paid]+list(truth),strict=True)):
        counts[z][(0 if i<16 else 2 if i<32 else 4)+y] += 1
    return {k:tuple(v) for k,v in counts.items()}


def bits(v,fallback):
    a,b,c,d,_,_ = v
    return (int(b>a) if a+b else fallback[0],
            int(b+d>a+c) if a+b+c+d else fallback[1])


def hits(v,fallback):
    a,b = bits(v,fallback)
    return v[4+a], v[4+b]


def defaults(paid):
    return tuple(int(sum(y for _,y in paid[:m])>m//2) for m in (16,32))


def global_bound(op,paid,truth,arcs):
    """Try all globally distinct binary edge colorings, including unsplit states."""
    k = len(op)//A
    edges = tuple(t[-1] for t in arcs)
    tab = tally(edges,paid,truth)
    vertices = sorted(set(op))
    incoming = {d:[e for e,v in enumerate(op) if v==d] for d in vertices}
    fallback = defaults(paid)
    base = [op[e] for e in edges]
    parent = {d:bits(total([tab.get(e,EMPTY) for e in incoming[d]]),fallback)[0]
              for d in vertices}
    # Fix the largest incoming edge at each destination to color zero.
    # The integer order of the other bits gives the smallest local mask
    # in every destination on a tie of the additive objective.
    free = [e for e,d in enumerate(op) if e!=incoming[d][-1]]
    choices = 1<<len(free)
    scores = []
    for index in range(choices):
        palette = [2*v for v in op]
        for j,e in enumerate(free):
            palette[e] += (index>>j)&1
        votes = {g:EMPTY for g in set(palette)}
        for e,v in tab.items():
            g = palette[e]
            votes[g] = add(votes[g],v)
        preserve = all(bits(v,fallback)[0] == parent[g//2] for g,v in votes.items())
        first,late = map(sum,zip(*(hits(v,fallback) for v in votes.values())))
        scores.append((first,late,preserve))
    result = dict(base=refit(base,paid,truth),all=refit(edges,paid,truth),
                  ceiling=sum(max(v[4:]) for v in tab.values()),
                  tested=sum(1<<(len(x)-1) for x in incoming.values()))
    for tag in KINDS:
        def key(index):
            first,late,same = scores[index]
            if tag == "preserve" and not same:
                return -1
            return first if tag=="early" else first+late if tag=="joint" else late
        best = max(range(choices),key=key)
        result[tag] = list(scores[best][:2])
        # Re-evaluate by explicit transition into each copy. Use a new reset
        # and test every reachable edge group, even those absent in all words.
        palette = [2*v for v in op]
        for j,e in enumerate(free):
            palette[e] += (best>>j)&1
        new = [1+palette[x] for x in range(A)]
        for s in range(2*k):
            new.extend(1+palette[(s//2)*A+x] for x in range(A))
        for e,v in enumerate(op):
            need(new[(1+2*(e//A))*A+e%A]==1+palette[e] and
                 new[(2+2*(e//A))*A+e%A]==1+palette[e],"copy transition")
        need(len(new)//A <= 16,"state budget")
        actual = []
        for arc in arcs:
            position = 0
            for e in arc:
                position = new[A*position+(e%A)]
            need(position==1+palette[arc[-1]],"refined execution")
            actual.append(position)
        need(refit(actual,paid,truth)==result[tag],"explicit score")
    return result,choices


def any_partition(records,fallback):
    """Exact optima with any number of incoming-edge parts for one destination."""
    parent = bits(total(records),fallback)[0]
    @lru_cache(None)
    def sums(mask):
        return total([v for j,v in enumerate(records) if mask>>j&1])

    @lru_cache(None)
    def rec(mask):
        if not mask:
            return (0,0,0,0)
        best = [-1]*4
        low = mask & (-mask)
        extra = mask-low
        while True:
            segment = extra | low
            v = sums(segment)
            a,b = hits(v,fallback)
            same = bits(v,fallback)[0] == parent
            scores = (a,b,b if same else -1,a+b)
            for j,(one,rest) in enumerate(zip(scores,rec(mask^segment),strict=True)):
                if min(one,rest)>=0:
                    best[j] = max(best[j],one+rest)
            if extra==0:
                break
            extra = (extra-1)&(mask-low)
        return tuple(best)
    return rec((1<<len(records))-1)


def unrestricted(op,arcs,paid,truth):
    counts = tally([t[-1] for t in arcs],paid,truth)
    return tuple(map(sum,zip(*[any_partition([counts.get(i,EMPTY) for i,d in enumerate(op) if d==u],
                                             defaults(paid)) for u in set(op)])))


def universal(trace):
    """Exact symbolic signature over all assignments of unary Boolean maps."""
    order,parity,seen = [],0,set()
    for e in reversed(trace):
        if e not in seen:
            order.append((e,parity))
            seen.add(e)
        parity ^= 1<<e
    return parity,tuple(order)


def partition_relaxation(records,fallback):
    """Allow independent bit assignments to distinct history signatures.

    Ignore constraints on histories unobserved in this fixture. Any split
    preserving all early outputs must also preserve the outputs of every
    class occupied here. Pool pure target classes after assigning voters.
    """
    forced = [v for v in records if sum(v[:4])]
    pure = [v[4:] for v in records if not sum(v[:4])]
    base = total(forced)
    parent = bits(base,fallback)[0]
    reachable = {EMPTY}
    for item in forced:
        reachable |= {add(v,item) for v in reachable}

    @lru_cache(None)
    def independent(options):
        return sum(max(a[x] for x in options) for a in pure)

    @lru_cache(None)
    def both(x,y):
        return sum(max(a[x[0]]+a[x[1]],a[y[0]]+a[y[1]]) for a in pure)

    best = [-1]*4
    for left in reachable:
        right = sub(base,left)
        x,y = bits(left,fallback),bits(right,fallback)
        early,late = add(hits(left,fallback),hits(right,fallback))
        best[0] = max(best[0],early+independent((x[0],y[0])))
        best[1] = max(best[1],late+independent((x[1],y[1])))
        best[3] = max(best[3],early+late+both(x,y))
        if ((sum(left[:4]) and x[0]!=parent) or (sum(right[:4]) and y[0]!=parent)):
            continue
        allowed = tuple(v[1] for v in (x,y) if v[0]==parent)
        if allowed:
            best[2] = max(best[2],late+independent(allowed))
    need(min(best)>=0,"invalid relaxation")
    return tuple(best)


def recurrent(op,arcs,paid,truth):
    ids = [(op[t[-1]],universal(t)) for t in arcs]
    counts = tally(ids,paid,truth)
    hits = sum(max(v[4:]) for v in counts.values())
    values = [partition_relaxation([v for (s,z),v in counts.items() if d==s],defaults(paid))
              for d in set(op)]
    return (hits,*map(sum,zip(*values)))


def main():
    load = lambda name:json.loads((ROOT/name).read_bytes())
    selection = load("projected.json")
    grades = load("projected_grade.json")
    recorded = load("split.json")
    expect = [(k,i) for k in LAWS for i in range(32)]
    for data in (selection,grades,recorded):
        need([(case["law"],case["index"]) for case in data]==expect,"case coverage")
    summary = {law:Counter() for law in (*LAWS,"all")}
    evidence = []
    for case,grade,answer in zip(selection,grades,recorded,strict=True):
        k,index = case["law"],case["index"]
        paid,goals,truth,_,_ = source(k,index)
        words = [w for w,y in paid]+goals
        need(len(set(words))==96,"distinct words")
        op,fresh = [table(case,j) for j in range(2)]
        for j,t in enumerate((op,fresh)):
            endpoints = [t[path(t,q)[-1]] for q in words]
            result = refit(endpoints,paid,truth)
            record = grade["grades"][j]["prior-project"]
            need(result[j]==record[0] and result[1]==record[1],"projected score")
            groups = tally(endpoints,paid,truth)
            need(all(not (min(v[:2]) if j==0 else min(v[0]+v[2],v[1]+v[3]))
                     for v in groups.values()),"base fit")
        traces = [path(op,w) for w in words]
        actual,tested = global_bound(op,paid,truth,traces)
        need(actual == answer["score"],"incoming split disagreement")
        many = unrestricted(op,traces,paid,truth)
        rec = recurrent(op,traces,paid,truth)
        two = (actual["early"][0],actual["late"][1],actual["preserve"][1],sum(actual["joint"]))
        need(many[:3] == two[:3] and many[3]>=two[3], "partition dominance")
        need(all(a>=b for a,b in zip(rec[1:],two,strict=True)),"binary upper bound")
        evidence.append([k,index,tested,many,rec])
        for group in (k,"all"):
            row = summary[group]
            row.update(cases=1,questions=len(goals),global_colorings=tested,
                       local_partitions=actual["tested"],arbitrary_edge=actual["ceiling"],
                       base16=actual["base"][0],base32=actual["base"][1],fresh32=result[1],
                       all16=actual["all"][0],all32=actual["all"][1],
                       edge16=two[0],edge32=two[1],preserve32=two[2],
                       joint=two[3],joint_many=many[3],
                       arbitrary_history=rec[0],relax16=rec[1],relax32=rec[2],
                       relax_preserve32=rec[3],relax_joint=rec[4])
    return dict(summary=summary,digest=fingerprint(evidence))


if __name__ == "__main__":
    print(json.dumps(main(),indent=2,sort_keys=True))
